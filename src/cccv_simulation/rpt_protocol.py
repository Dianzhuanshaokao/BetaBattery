"""Coupled nominal two-mode RPT, conditioned on an explicit cell/RPT state.

The voltage references are approved proxies. This module does not authorize a
numerical job, infer a hidden initial state, or claim measured event timing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
import json
import math
from numbers import Real
from pathlib import Path
import traceback
from typing import Any

import numpy as np

from cccv_simulation.ageing_forward import (
    JouleMj1SevenDForward,
    _contains_counterfactual_marker,
    _rpt100_parameter_state_provenance,
)
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.state_transfer import cache_physical_state
from cccv_simulation.wetted_domain import SolidLithiumInventory, build_joule_mj1_wetted_domain_dfn
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff, evaluate_wetted_initial_state,
    wetted_audit_runtime_kwargs,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_CODE = "DMMMM"
SOC_PULSE_CHARGE_CORRECTION_AH = .019344  # Official SOC_Data label convention, not a physical current.
_NEGATIVE_JTOT_ATOL_A_M2 = 1e-10
_BASE_ATOL = 1e-12


@dataclass(frozen=True)
class ContinuousCCCVAction:
    """An explicitly supplied first-stage C-rate and CC/CV voltage cutoff.

    This action has its own identity and never falls back to a nearby M/D/H
    code. ``nominal_equivalent_code`` is populated only for exact registered
    coordinate equality and is metadata, not the action used by the solver.
    """

    c_rate: float
    cutoff_voltage_v: float
    action_id: str
    source: str = "explicit_continuous_c1_v1"

    def __post_init__(self) -> None:
        for name in ("c_rate", "cutoff_voltage_v"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite real number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite real number")
        if float(self.c_rate) <= 0.0:
            raise ValueError("c_rate must be positive")
        if not 2.5 < float(self.cutoff_voltage_v) <= 4.2:
            raise ValueError("cutoff_voltage_v must be above 2.5 V and at most 4.2 V")
        if not isinstance(self.action_id, str) or not self.action_id.strip():
            raise ValueError("action_id must be a nonempty string")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a nonempty string")
        object.__setattr__(self, "c_rate", float(self.c_rate))
        object.__setattr__(self, "cutoff_voltage_v", float(self.cutoff_voltage_v))

    @property
    def nominal_equivalent_code(self) -> str | None:
        return next(
            (
                code
                for code, pair in FIRST_CHARGE.items()
                if (self.c_rate, self.cutoff_voltage_v) == pair
            ),
            None,
        )

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": "continuous_cccv_action",
            "protocol_code": "CONTINUOUS",
            "action_id": self.action_id,
            "c1_c_rate": self.c_rate,
            "v1_cutoff_voltage_v": self.cutoff_voltage_v,
            "source": self.source,
            "nominal_equivalent_code": self.nominal_equivalent_code,
        }


def load_nominal_rpt_method_contract(path=None):
    path = Path(path or PROJECT_ROOT / "configs/internal/joule_mj1_rpt_protocol.json")
    contract = json.loads(path.read_text(encoding="utf-8"))
    _require_method(contract)
    return contract


def _require_method(contract):
    expected = {
        "reference_rule": "fresh_first_logged_row_per_charge_mode",
        "mode_order_c_rate": [.1, .5], "source_matched": False,
        "controller_stop_event_verified": False, "source_sample_time_alignment_verified": False,
        "model_soc_role": "charge_normalized_response_not_forced_to_aged_source_soc",
        "m_handoff_rule": "two_mode_protocol_complete_only",
        "rpt_anchor_rule": "effective_11d_state_at_0p1c_discharge_start_then_complete_0p5c_mode",
    }
    if any((contract.get(k) is not v if isinstance(v, bool) else contract.get(k) != v)
           for k, v in expected.items()):
        raise ValueError("nominal RPT method differs from the approved contract")


def _valid_counterfactual_action_entry(action: Any) -> bool:
    if isinstance(action, str):
        return action in ("M", "D", "H")
    if not isinstance(action, Mapping) or action.get("kind") != "continuous_cccv_action":
        return False
    try:
        candidate = ContinuousCCCVAction(
            c_rate=action["c1_c_rate"],
            cutoff_voltage_v=action["v1_cutoff_voltage_v"],
            action_id=action["action_id"],
            source=action["source"],
        )
    except (KeyError, TypeError, ValueError):
        return False
    return (
        action.get("protocol_code") == "CONTINUOUS"
        and action.get("nominal_equivalent_code") == candidate.nominal_equivalent_code
    )


def _valid_continuous_cycle_provenance(provenance: Mapping[str, Any]) -> bool:
    action = provenance.get("continuous_action")
    return (
        provenance.get("protocol_code") == "CONTINUOUS"
        and provenance.get("protocol_mode") == "counterfactual_cccv"
        and provenance.get("is_counterfactual") is True
        and isinstance(action, Mapping)
        and _valid_counterfactual_action_entry(action)
    )


def _validate_observed_soc(observed, reference):
    if observed is None:
        return
    expected = {
        "pulse_rpt_cycles": [100, 200, 300, 400],
        "pulse_preparation_charge_c_rate": reference["charge_c_rates"],
        "pulse_nominal_soc_targets_pct": reference["nominal_soc_targets_pct"],
    }
    if (observed.get("cell_id") != reference["cell_id"] or observed.get("protocol_code") != reference["protocol_code"]
            or any(not np.array_equal(observed.get(k), v) for k, v in expected.items())):
        raise ValueError("observed SOC axes must retain the requested cell source identity")
    soc = np.asarray(observed.get("pulse_actual_soc_targets_pct"), dtype=float)
    if soc.shape != (4, 2, 17) or not np.isfinite(soc).all() or np.any((soc <= 0) | (soc >= 100)):
        raise ValueError("observed actual SOC must be finite on the registered source axes")


def _initial_handoff(*, full_parameter_values, log10_7d_parameters, solver_factory,
                     max_step_duration, var_pts, boundary, amount_tolerance_mol,
                     volume_tolerance_m3, positive_current_candidate: bool = False,
                     material_volume_porosity_candidate: bool = False,
                     equation_diagnostic=None, step_runtime_cache=None):
    """Read model initial inventories without solving an ODE or inventing a state."""
    if boundary.accessible_fraction != 1:
        raise ValueError("registered RPT100 effective anchor requires fraction one")
    if type(material_volume_porosity_candidate) is not bool:
        raise TypeError("material_volume_porosity_candidate must be a bool")
    probe = JouleMj1SevenDForward(
        full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
        solver=solver_factory(), max_step_duration=max_step_duration, var_pts=var_pts,
        step_runtime_cache=step_runtime_cache,
    )
    if equation_diagnostic is not None:
        from cccv_simulation.equation_diagnostic import (
            apply_diagnostic_parameter_overrides,
        )

        probe.parameter_values = apply_diagnostic_parameter_overrides(
            probe.parameter_values, equation_diagnostic
        )
        probe.model = build_joule_mj1_wetted_domain_dfn(
            positive_current_candidate=positive_current_candidate,
            material_volume_porosity_candidate=material_volume_porosity_candidate,
            model_option_overrides=equation_diagnostic.model_option_overrides,
            submodel_hook=equation_diagnostic.submodel_hook,
            metal_porosity_lambda=equation_diagnostic.metal_porosity_lambda,
            metal_porosity_reference_profile=equation_diagnostic.metal_porosity_reference_profile,
        )
    elif material_volume_porosity_candidate:
        probe.model = build_joule_mj1_wetted_domain_dfn(
            positive_current_candidate=positive_current_candidate,
            material_volume_porosity_candidate=True,
        )
    elif positive_current_candidate:
        probe.model = build_joule_mj1_wetted_domain_dfn(positive_current_candidate=True)
    else:
        probe.model = build_joule_mj1_wetted_domain_dfn()
    probe._wire_explicit_dead_lithium_state()
    initial = evaluate_wetted_initial_state(
        probe.model, probe.parameter_values, probe.solver, probe.var_pts, fraction=1,
        **wetted_audit_runtime_kwargs(
            probe, model=probe.model, solver=probe.solver, var_pts=probe.var_pts
        ),
    )
    li = initial["electrolyte_lithium_mol"]
    pore = initial["accessible_pore_volume_m3"]
    if (abs(li - boundary.local.jelly_roll_lithium_mol) > amount_tolerance_mol
            or abs(pore - boundary.local.pore_volume_m3) > volume_tolerance_m3):
        raise ValueError("RPT explicit initial boundary differs from model inventories")
    return WettedDomainHandoff(1, 1, li, li, pore, SolidLithiumInventory(**initial["solid_lithium_mol"]))


def _incoming_state(
    rpt_cycle,
    anchor,
    state,
    provenance,
    *,
    cell_id=1,
    history_code="DMMMM",
    incoming_protocol_mode="m_cycle",
):
    if incoming_protocol_mode not in ("m_cycle", "nominal_cccv", "counterfactual_cccv"):
        raise ValueError(
            "incoming_protocol_mode must be 'm_cycle', 'nominal_cccv', or "
            f"'counterfactual_cccv', got {incoming_protocol_mode!r}"
        )
    if anchor and incoming_protocol_mode != "m_cycle":
        raise ValueError("anchored tail mode requires incoming_protocol_mode='m_cycle'")
    if incoming_protocol_mode != "counterfactual_cccv" and _contains_counterfactual_marker(provenance):
        raise ValueError("counterfactual provenance cannot enter a nominal RPT")
    if anchor and state is None:
        _rpt100_parameter_state_provenance(provenance, cell_id=cell_id, rpt_cycle=rpt_cycle)
        return
    if state is None:
        raise ValueError("an explicit native incoming RPT state is required")
    if anchor:
        allowed_kinds = {"pybamm_solution", "explicit_endpoint_state_correction"}
        if (provenance.get("cell_id") != cell_id or provenance.get("rpt_cycle") != rpt_cycle
                or provenance.get("completed_event") != f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
                or provenance.get("state_kind") not in allowed_kinds):
            raise ValueError("incoming native RPT anchor must identify its full-charge state")
    elif incoming_protocol_mode == "counterfactual_cccv":
        if (
            provenance.get("cell_id") != cell_id
            or provenance.get("completed_cycle") != rpt_cycle
            or provenance.get("completed_event") != "m_cycle_complete"
            or provenance.get("state_kind") != "pybamm_solution"
            or provenance.get("protocol_code") not in ("M", "D", "H", "CONTINUOUS")
            or provenance.get("upstream_protocol_mode") not in ("nominal_cccv", "counterfactual_cccv")
            or provenance.get("incoming_protocol_code") == "MSCC"
        ):
            raise ValueError("incoming counterfactual RPT requires a completed native CCCV state")
        if provenance.get("protocol_code") == "CONTINUOUS" and not _valid_continuous_cycle_provenance(provenance):
            raise ValueError("incoming continuous RPT requires explicit simulated C1/V1 provenance")
    elif incoming_protocol_mode == "nominal_cccv":
        expected_code = history_code[
            min(max(rpt_cycle // 100 - 1, 0), len(history_code) - 1)
        ] if isinstance(history_code, str) and history_code else None
        if (
            provenance.get("cell_id") != cell_id
            or provenance.get("completed_cycle") != rpt_cycle
            or provenance.get("completed_event") != "m_cycle_complete"
            or provenance.get("protocol_code") != expected_code
            or provenance.get("state_kind") != "pybamm_solution"
            or provenance.get("upstream_protocol_mode") != "nominal_cccv"
            or provenance.get("incoming_protocol_code") == "MSCC"
        ):
            raise ValueError(
                "incoming RPT from nominal CCCV must follow its completed nominal cycle"
            )
    elif (provenance.get("cell_id") != cell_id or provenance.get("completed_cycle") != rpt_cycle
          or provenance.get("completed_event") != "m_cycle_complete"
          or (isinstance(history_code, str) and len(history_code) > 0 and provenance.get("protocol_code") != history_code[min(max(rpt_cycle // 100 - 1, 0), len(history_code) - 1)])
          or provenance.get("state_kind") != "pybamm_solution"):
        raise ValueError("incoming RPT must follow the completed M at the same cycle")


def _negative_jtot_atol_audit_matches_batch(audit, batch, candidate_atol):
    """Require one correctly mapped component-atol audit for each accepted step."""
    steps = batch["steps"]
    if not isinstance(audit, list) or len(audit) != len(steps):
        return False
    for step_index, entry in enumerate(audit):
        if not isinstance(entry, dict):
            return False
        state_count = entry.get("state_count")
        rhs_count = entry.get("rhs_count")
        alg_count = entry.get("alg_count")
        thermal_enabled = entry.get("negative_jtot_atol_thermal_enabled", False)
        diagnostic_state_count = entry.get("issue38_flux_diagnostic_state_count", 0)
        if type(thermal_enabled) is not bool:
            return False
        if (
            isinstance(diagnostic_state_count, bool)
            or not isinstance(diagnostic_state_count, int)
            or diagnostic_state_count not in (0, 18)
            or (not thermal_enabled and diagnostic_state_count != 0)
        ):
            return False
        expected_rhs = (153 if thermal_enabled else 152) + diagnostic_state_count
        no_cv_count = expected_rhs + 28
        cv_count = expected_rhs + 29
        if state_count == no_cv_count:
            expected_alg = 28
        elif state_count == cv_count:
            expected_alg = 29
        else:
            return False
        indices = entry.get("state_indices")
        if (type(state_count) is not int or type(rhs_count) is not int
                or type(alg_count) is not int
                or rhs_count != expected_rhs or alg_count != expected_alg
                or state_count != rhs_count + alg_count
                or not isinstance(indices, list) or len(indices) != 5
                or any(type(index) is not int or index < rhs_count or index >= state_count
                    for index in indices)
                or len(set(indices)) != 5
                or entry.get("unchanged_count") != state_count - 5
                or entry.get("negative_jtot_atol_a_m2") != candidate_atol
                or entry.get("base_atol") != _BASE_ATOL
                or type(entry.get("scale")) not in (int, float)
                or entry["scale"] != 1.0
                or type(entry.get("reference")) not in (int, float)
                or entry["reference"] != 0.0
                or not isinstance(entry.get("run_key"), str) or not entry["run_key"]
                or type(entry.get("model_identity")) is not int
                or not isinstance(entry.get("variable_name"), str) or not entry["variable_name"]
                or not isinstance(entry.get("variable_aliases"), list)
                or not entry["variable_aliases"]
                or entry.get("initial_source") not in ("model.atol", "solver.atol")
                or entry.get("negative_jtot_atol_allow_cv") is not True
                or entry.get("applied_before_solver_setup") is not True
                or not isinstance(entry.get("phase"), str)
                or not entry["phase"]
                or type(entry.get("step_index")) is not int
                or entry["step_index"] != step_index):
            return False
        if thermal_enabled:
            thermal = entry.get("thermal_state")
            if (
                not isinstance(thermal, Mapping)
                or thermal.get("variable_name") != "Volume-averaged cell temperature [K]"
                or thermal.get("rhs_count") != expected_rhs
                or thermal.get("issue38_flux_diagnostic_state_count", 0)
                != diagnostic_state_count
                or not isinstance(thermal.get("state_indices"), list)
                or len(thermal["state_indices"]) != 1
                or type(thermal["state_indices"][0]) is not int
                or not 0 <= thermal["state_indices"][0] < rhs_count
                or thermal.get("scale") != 298.15
                or thermal.get("reference") != 0.0
            ):
                return False
        target_atols = entry.get("model_atol_values_at_state_indices")
        if (not isinstance(target_atols, list) or len(target_atols) != 5
                or any(value != candidate_atol for value in target_atols)):
            return False
        cv_indices = entry.get("cv_current_state_indices")
        cv_atols = entry.get("cv_current_atol_values")
        if (not isinstance(cv_indices, list) or not isinstance(cv_atols, list)
                or not isinstance(entry.get("cv_current_variable_aliases"), list)
                or len(cv_indices) != len(cv_atols)):
            return False
        if state_count == no_cv_count and (cv_indices or cv_atols):
            return False
        if state_count == no_cv_count and entry["cv_current_variable_aliases"]:
            return False
        if state_count == cv_count and (
                len(cv_indices) != 1
                or type(cv_indices[0]) is not int
                or cv_indices[0] < rhs_count or cv_indices[0] >= state_count
                or cv_indices[0] in indices
                or cv_atols != [_BASE_ATOL]
                or not entry["cv_current_variable_aliases"]
                or entry.get("cv_current_variable_name") != "Current variable [A]"):
            return False
    return True


def _progress_snapshot(result, current_batch):
    fields = (
        "cell_id", "rpt_cycle", "reference_id", "status", "source_matched",
        "full_rpt_protocol_complete", "anchor_at_0p1c_discharge",
        "material_volume_porosity_candidate", "parameter_truth_available",
        "verdict_emitted", "accepted_batch_count", "completed_step_count",
    )
    snapshot = {key: result[key] for key in fields if key in result}
    if result.get("m1_gate") is not None:
        snapshot["m1_gate"] = result["m1_gate"]
    if current_batch is not None:
        batch = current_batch.get("batch", {})
        snapshot["current_batch"] = {
            **{
                key: batch[key]
                for key in (
                    "rpt_cycle", "batch_index", "mode_c_rate", "kind",
                    "soc_index", "nominal_soc_target_pct", "reference_id",
                )
                if key in batch
            },
            "status": current_batch.get("status"),
            "accepted_for_continuation": current_batch.get("accepted_for_continuation"),
        }
        if result.get("status") not in {"running", "completed"} or result.get("m1_gate") is not None:
            snapshot["current_batch_record"] = current_batch
    if result.get("solver_progress") is not None:
        snapshot["solver_progress"] = result["solver_progress"]
    for key in ("failure_message", "failure_traceback"):
        if key in result:
            snapshot[key] = result[key]
    return snapshot


def _positive_charge(steps):
    value = -sum(float(s["discharge_capacity_change_ah"]) for s in steps)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("RPT charge response must be finite and positive")
    return value


def _pulse_records(records, reference, observed):
    """Compute SOC response using the official label convention after full charge."""
    diagnostics = []
    for mode_index, rate in enumerate((.1, .5)):
        points = [r for r in records if r["batch"]["mode_c_rate"] == rate
                  and r["batch"]["kind"] == "pulse_point"]
        if not points:
            continue  # The RPT100 0.1C prefix is conditioned, not simulated.
        full = [r for r in records if r["batch"]["mode_c_rate"] == rate
                and r["batch"]["kind"] == "full_charge"]
        if len(points) != 17 or len(full) != 1:
            raise ValueError("SOC response requires all17 points and the final charge")
        increments = [_positive_charge(r["forward"]["step_results"][:1]) for r in points]
        increments.append(_positive_charge(full[0]["forward"]["step_results"]))
        net = np.cumsum(increments) - np.arange(18) * SOC_PULSE_CHARGE_CORRECTION_AH
        if not np.isfinite(net).all() or net[-1] <= 0:
            raise ValueError("RPT charge-normalized response has invalid net charge")
        soc = np.round(100 * net[:-1] / net[-1], 2)
        if np.any((soc <= 0) | (soc >= 100)):
            raise ValueError("RPT charge-normalized SOC response is outside (0,100)")
        for i, record in enumerate(points):
            batch = record["batch"]
            steps = record["forward"]["step_results"]
            delta = float(steps[1]["end_voltage_v"]) - float(steps[2]["end_voltage_v"])
            if not math.isfinite(delta) or delta <= 0:
                raise ValueError("model pulse voltage drop must be finite and positive")
            source_soc = None
            if observed is not None:
                hit = np.flatnonzero(np.asarray(observed["pulse_rpt_cycles"]) == batch["rpt_cycle"])
                if hit.size == 1:
                    source_soc = float(np.asarray(observed["pulse_actual_soc_targets_pct"])[hit[0], mode_index, i])
            diagnostics.append({
                "alignment_basis": "nominal_reference_voltage", "cell_id": reference["cell_id"],
                "rpt_cycle": batch["rpt_cycle"], "preparation_charge_c_rate": rate,
                "nominal_soc_target_pct": batch["nominal_soc_target_pct"],
                "source_actual_soc_target_pct": source_soc,
                "model_charge_normalized_soc_pct": float(soc[i]),
                "soc_definition_id": "official_v1.0.4_SOC_Data",
                "reference_id": reference["reference_id"],
                "source_reference_voltage_v": float(np.asarray(reference["reference_voltage_v"])[mode_index, i]),
                "official_dcir_extractor_cycle": batch["rpt_cycle"] in (100, 200, 300, 400),
                "full_pulse_sequence_complete": True, "model_dcir_candidate_available": True,
                "v_pre_v": float(steps[1]["end_voltage_v"]),
                "v_pulse_10s_v": float(steps[2]["end_voltage_v"]),
                "resistance_ohm": delta / 7., "source_matched": False,
                "source_sample_time_alignment_verified": False,
                "cross_source_dcir_likelihood_qualified": False,
            })
    return diagnostics


def run_nominal_rpt(
    *, rpt_cycle, reference, starting_solution, starting_state_provenance,
    boundary, handoff, mechanical_lam_increment_mol, full_parameter_values,
    log10_7d_parameters, solver_factory, max_step_duration, var_pts,
    amount_tolerance_mol, volume_tolerance_m3, ec_partial_molar_volume_m3_mol,
    anchor_at_0p1c_discharge=False, positive_current_candidate: bool = False,
    material_volume_porosity_candidate: bool = False,
    negative_jtot_atol_a_m2: float | None = None,
    thermal_config: Mapping[str, Any] | None = None,
    incoming_protocol_mode: str = "m_cycle",
    method_contract=None, observed=None,
    on_accepted_batch=None, on_full_charge_state=None, publish_progress=None,
    mode_c_rates: Sequence[float] | None = None,
    flux_diagnostic_accumulators: bool = False,
    equation_diagnostic=None,
    m1_reference_capacity_ah: float | None = None,
    m1_reference_source: str | None = None,
    m1_only: bool = False,
    counterfactual_action_history: Sequence[Any] | None = None,
    allow_beyond_rpt500: bool = False,
    anode_overhang_params=None,
    anode_overhang_state=None,
):
    """Execute every required batch once; only whole success releases a next M.

    Run numerical work on CPUcompute using the supplied cell/RPT identity.
    Accepted batches may be persisted by the callback before proceeding.
    Progress callbacks receive current identity, counters and solver events,
    without cumulative batch/audit history. Failures retain the current batch
    diagnostic and traceback; complete history remains in the returned result.
    Native state and boundary objects are returned only on whole success.
    """
    if type(positive_current_candidate) is not bool:
        raise ValueError("positive_current_candidate must be boolean")
    if type(material_volume_porosity_candidate) is not bool:
        raise ValueError("material_volume_porosity_candidate must be boolean")
    if (anode_overhang_params is None) != (anode_overhang_state is None):
        raise ValueError("anode overhang parameters and state must be supplied together")
    if anode_overhang_params is not None:
        from cccv_simulation.anode_overhang import (
            AnodeOverhangParameters,
            AnodeOverhangState,
        )

        if not isinstance(anode_overhang_params, AnodeOverhangParameters):
            raise TypeError("anode_overhang_params must be AnodeOverhangParameters")
        if not isinstance(anode_overhang_state, AnodeOverhangState):
            raise TypeError("anode_overhang_state must be AnodeOverhangState")
        anode_overhang_state.validate(anode_overhang_params)
    if type(m1_only) is not bool:
        raise ValueError("m1_only must be boolean")
    if type(flux_diagnostic_accumulators) is not bool:
        raise TypeError("flux_diagnostic_accumulators must be a bool")
    if m1_reference_capacity_ah is not None:
        if isinstance(m1_reference_capacity_ah, bool) or not isinstance(
            m1_reference_capacity_ah, Real
        ) or not math.isfinite(float(m1_reference_capacity_ah)) or float(
            m1_reference_capacity_ah
        ) <= 0:
            raise ValueError("M1 reference capacity must be finite and positive")
    if m1_only and m1_reference_capacity_ah is None:
        raise ValueError("m1_only requires the registered observed endpoint capacity")
    if (negative_jtot_atol_a_m2 is not None
            and (type(negative_jtot_atol_a_m2) not in (float, int)
                 or negative_jtot_atol_a_m2 != _NEGATIVE_JTOT_ATOL_A_M2)):
        raise ValueError("negative_jtot_atol_a_m2 must be the registered 1e-10 candidate or None")
    if negative_jtot_atol_a_m2 is not None and not positive_current_candidate:
        raise ValueError("negative jtot component atol requires the positive-current candidate")
    if equation_diagnostic is not None:
        from cccv_simulation.equation_diagnostic import (
            EquationDiagnosticSpec,
            apply_diagnostic_parameter_overrides,
        )

        if not isinstance(equation_diagnostic, EquationDiagnosticSpec):
            raise TypeError("equation_diagnostic must be an EquationDiagnosticSpec or None")
        full_parameter_values = apply_diagnostic_parameter_overrides(
            full_parameter_values, equation_diagnostic
        )
    _require_method(method_contract if method_contract is not None else load_nominal_rpt_method_contract())
    if incoming_protocol_mode == "counterfactual_cccv":
        if type(allow_beyond_rpt500) is not bool:
            raise TypeError("allow_beyond_rpt500 must be a bool")
        if rpt_cycle > 500 and not allow_beyond_rpt500:
            raise ValueError("counterfactual RPT beyond RPT500 requires allow_beyond_rpt500=True")
        if rpt_cycle > 500 and not counterfactual_action_history:
            raise ValueError("beyond-RPT500 counterfactual RPT requires an explicit stopping/action history")
        if not isinstance(counterfactual_action_history, Sequence) or isinstance(
            counterfactual_action_history, (str, bytes)
        ) or any(not _valid_counterfactual_action_entry(action) for action in counterfactual_action_history):
            raise ValueError("counterfactual_action_history must contain registered or explicit C1/V1 actions")
        if (isinstance(starting_state_provenance, Mapping)
            and starting_state_provenance.get("protocol_code") == "CONTINUOUS") and (
            not counterfactual_action_history
            or counterfactual_action_history[-1] != starting_state_provenance.get("continuous_action")
        ):
            raise ValueError("counterfactual RPT action history differs from the last executed C1/V1 action")
    plan = nominal_rpt_batch_plan(
        rpt_cycle,
        reference,
        anchor_at_0p1c_discharge=anchor_at_0p1c_discharge,
        mode_c_rates=mode_c_rates,
    )
    _validate_observed_soc(observed, reference)
    if on_full_charge_state is not None and not callable(on_full_charge_state):
        raise TypeError("on_full_charge_state must be callable")
    if (
        on_full_charge_state is not None
        and sorted(plan["selected_mode_rates"]) != [0.1, 0.5]
    ):
        raise ValueError(
            "only the complete two-mode nominal RPT may stage a continuation checkpoint"
        )
    cell_id, history_code = reference["cell_id"], reference["protocol_code"]
    from cccv_simulation.step_runtime_cache import StepRuntimeCache

    step_runtime_cache = StepRuntimeCache()
    _incoming_state(
        rpt_cycle,
        anchor_at_0p1c_discharge,
        starting_solution,
        starting_state_provenance,
        cell_id=cell_id,
        history_code=history_code,
        incoming_protocol_mode=incoming_protocol_mode,
    )
    result = {
        "cell_id": cell_id, "rpt_cycle": rpt_cycle, "reference_id": reference["reference_id"],
        "status": "running", "source_matched": False, "full_rpt_protocol_complete": False,
        "controller_stop_event_verified": False, "source_sample_time_alignment_verified": False,
        "parameter_truth_available": False, "verdict_emitted": False,
        "anchor_at_0p1c_discharge": anchor_at_0p1c_discharge,
        "material_volume_porosity_candidate": material_volume_porosity_candidate,
        "batches": [], "accepted_batch_count": 0, "completed_step_count": 0,
        "completed_model_time_s": 0.0,
        "continuation_state_provenance": None, "pulse_diagnostics": [],
        "capacity_observation_record": None,
        "m1_gate": None,
        "solver_progress": None,
    }
    if incoming_protocol_mode == "counterfactual_cccv":
        result.update(
            protocol_mode="counterfactual_cccv", is_counterfactual=True,
            checkpoint_origin="counterfactual_simulated", nominal_history_matched=False,
            upstream_protocol_mode="counterfactual_cccv",
            counterfactual_action_history=list(counterfactual_action_history),
            beyond_registered_rpt500_domain=bool(rpt_cycle > 500),
        )
    if negative_jtot_atol_a_m2 is not None:
        result.update(
            negative_jtot_atol_a_m2=negative_jtot_atol_a_m2,
            base_atol=_BASE_ATOL,
            negative_jtot_atol_audit=[],
        )
    current_batch = None
    def publish(payload):
        if publish_progress is not None:
            publish_progress(_progress_snapshot(payload, current_batch))
    state, provenance, lam = starting_solution, dict(starting_state_provenance), mechanical_lam_increment_mol
    current_anode_overhang_state = anode_overhang_state
    publish(result)
    with corrected_spatial_averages():
        if state is None:
            initial_handoff_kwargs = dict(
                full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
                solver_factory=solver_factory, max_step_duration=max_step_duration, var_pts=var_pts,
                boundary=boundary, amount_tolerance_mol=amount_tolerance_mol,
                volume_tolerance_m3=volume_tolerance_m3,
            )
            if positive_current_candidate:
                initial_handoff_kwargs["positive_current_candidate"] = True
            if material_volume_porosity_candidate:
                initial_handoff_kwargs["material_volume_porosity_candidate"] = True
            if equation_diagnostic is not None:
                initial_handoff_kwargs["equation_diagnostic"] = equation_diagnostic
            initial_handoff_kwargs["step_runtime_cache"] = step_runtime_cache
            handoff = _initial_handoff(**initial_handoff_kwargs)
        for batch in plan["batches"]:
            result["solver_progress"] = None
            attempt = {"batch": batch, "status": "running", "accepted_for_continuation": False}
            result["batches"].append(attempt)
            current_batch = attempt
            publish(result)
            runner = None

            def publish_jtot_atol_audit():
                if negative_jtot_atol_a_m2 is None:
                    return
                audit = getattr(runner, "negative_jtot_atol_audit", None)
                if not isinstance(audit, list):
                    audit = []
                attempt["negative_jtot_atol_audit"] = list(audit)
                result["negative_jtot_atol_audit"] = [
                    entry
                    for item in result["batches"]
                    for entry in item.get("negative_jtot_atol_audit", [])
                ]
                json.dumps(result["negative_jtot_atol_audit"], allow_nan=False)

            try:
                def solver_progress(event):
                    publish_jtot_atol_audit()
                    result["solver_progress"] = {
                        **event, "rpt_cycle": rpt_cycle, "batch_index": batch["batch_index"],
                    }
                    publish(result)

                runner_kwargs = dict(
                    full_parameter_values=full_parameter_values, log10_7d_parameters=log10_7d_parameters,
                    handoff=handoff, solver=solver_factory(), amount_tolerance_mol=amount_tolerance_mol,
                    volume_tolerance_m3=volume_tolerance_m3, max_step_duration=max_step_duration,
                    var_pts=var_pts, progress_callback=solver_progress,
                    step_runtime_cache=step_runtime_cache,
                    flux_diagnostic_accumulators=flux_diagnostic_accumulators,
                )
                if positive_current_candidate:
                    runner_kwargs["positive_current_candidate"] = True
                if material_volume_porosity_candidate:
                    runner_kwargs["material_volume_porosity_candidate"] = True
                if thermal_config is not None:
                    runner_kwargs["thermal_config"] = thermal_config
                if equation_diagnostic is not None:
                    runner_kwargs["equation_diagnostic"] = equation_diagnostic
                if negative_jtot_atol_a_m2 is not None:
                    runner_kwargs["negative_jtot_atol_a_m2"] = negative_jtot_atol_a_m2
                    runner_kwargs["negative_jtot_atol_allow_cv"] = True
                runner = JouleMj1WettedDomainForward(**runner_kwargs)
                if thermal_config is not None:
                    options = dict(runner.model.options)
                    if (
                        options.get("thermal") != "lumped"
                        or options.get("use lumped thermal capacity") != "true"
                    ):
                        raise ValueError(
                            "RPT thermal execution requires lumped thermal mode and lumped heat capacity"
                        )
                kwargs = dict(starting_solution=state, starting_state_provenance=provenance,
                              boundary=boundary, mechanical_lam_increment_mol=lam,
                              ec_partial_molar_volume_m3_mol=ec_partial_molar_volume_m3_mol)
                if anode_overhang_params is not None:
                    kwargs["anode_overhang_params"] = anode_overhang_params
                    kwargs["anode_overhang_state"] = current_anode_overhang_state
                if state is None:
                    coupled = runner.run_coupled_rpt100_anchor(batch=batch, **kwargs)
                else:
                    if incoming_protocol_mode == "counterfactual_cccv" or allow_beyond_rpt500:
                        kwargs["incoming_protocol_mode"] = incoming_protocol_mode
                        kwargs["allow_beyond_rpt500"] = allow_beyond_rpt500
                    coupled = runner.run_coupled_rpt_batch(batch=batch, **kwargs)
                publish_jtot_atol_audit()
                next_anode_overhang_state = coupled.pop("_anode_overhang_state", None)
                solved = coupled.pop("forward")
                record = {k: asdict(v) if hasattr(v, "__dataclass_fields__") else v for k, v in coupled.items()}
                if negative_jtot_atol_a_m2 is not None:
                    audit = getattr(runner, "negative_jtot_atol_audit", None)
                    record["negative_jtot_atol_audit"] = list(audit) if isinstance(audit, list) else []
                record["forward"] = {k: v for k, v in solved.items() if k not in ("continuation_solution", "final_state")}
                record["batch"] = batch
                attempt.clear()
                attempt.update(record)
                publish_jtot_atol_audit()
                if not record["accepted_for_continuation"]:
                    result["status"] = record["status"]
                    forward_rec = record.get("forward") if isinstance(record.get("forward"), Mapping) else {}
                    for diag_key in (
                        "failure_message",
                        "failure_traceback",
                        "solver_error_event",
                        "failure_step_diagnostic",
                    ):
                        diag_val = record.get(diag_key)
                        if diag_val is None:
                            diag_val = forward_rec.get(diag_key)
                        if diag_val is not None:
                            result[diag_key] = diag_val
                    publish(result)
                    return result
                if (negative_jtot_atol_a_m2 is not None
                        and not _negative_jtot_atol_audit_matches_batch(
                            record.get("negative_jtot_atol_audit"), batch,
                            negative_jtot_atol_a_m2)):
                    record["source_coupled_acceptance"] = True
                    record["accepted_for_continuation"] = False
                    record["status"] = "rpt_jtot_atol_audit_rejected"
                    attempt.clear()
                    attempt.update(record)
                    raise ValueError(
                        "RPT batch jtot-atol audit must cover every step with the registered dynamic mapping"
                    )
                if (record["status"] != "completed" or not record["boundary_update"]["accepted"]
                        or not record["dryout_observables"]["physical_state_valid"]
                        or not math.isfinite(record["whole_cell_lithium_balance_residual_mol"])
                        or abs(record["whole_cell_lithium_balance_residual_mol"]) > amount_tolerance_mol):
                    raise ValueError("RPT batch returned inconsistent coupled acceptance")
                if (solved.get("status") != "completed" or solved.get("cell_id") != cell_id
                        or solved.get("cycle_number") != rpt_cycle
                        or solved.get("phase") != "rpt_protocol_batch"
                        or solved.get("protocol_code") != history_code):
                    raise ValueError("RPT batch returned inconsistent forward identity")
                _validate_rpt_batch_record(record, solved, rpt_cycle, cell_id=cell_id, history_code=history_code)
                result["accepted_batch_count"] += 1
                result["completed_step_count"] += solved["completed_event_count"]
                if on_accepted_batch is not None:
                    on_accepted_batch(attempt, solved)
                if anode_overhang_params is not None:
                    if next_anode_overhang_state is None:
                        raise ValueError("accepted RPT batch did not return its overhang state")
                    current_anode_overhang_state = next_anode_overhang_state
                state = solved["continuation_solution"].last_state
                cache_physical_state(state)
                boundary, handoff = rebuild_boundary_and_handoff(record)
                lam = record["mechanical_lam_increment_mol"]
                provenance = dict(solved["continuation_state_provenance"])
                step_seconds = sum(
                    float(step["end_time_s"]) - float(step["start_time_s"])
                    for step in solved["step_results"]
                )
                result["completed_model_time_s"] += step_seconds
                if (
                    on_full_charge_state is not None
                    and batch["kind"] == "full_charge"
                    and batch["mode_c_rate"] == 0.1
                ):
                    checkpoint_provenance = dict(provenance)
                    checkpoint_provenance["batch_completed_event"] = checkpoint_provenance.get(
                        "completed_event"
                    )
                    checkpoint_provenance["completed_event"] = (
                        f"rpt{rpt_cycle}_full_charge_after_soc_pulses"
                    )
                    checkpoint_provenance["material_volume_porosity_candidate"] = bool(
                        material_volume_porosity_candidate
                    )
                    checkpoint_provenance["positive_current_candidate"] = bool(
                        positive_current_candidate
                    )
                    if incoming_protocol_mode == "nominal_cccv":
                        checkpoint_provenance["upstream_protocol_mode"] = "nominal_cccv"
                        checkpoint_provenance["incoming_protocol_code"] = history_code[
                            min(max(rpt_cycle // 100 - 1, 0), len(history_code) - 1)
                        ]
                    elif incoming_protocol_mode == "counterfactual_cccv":
                        checkpoint_provenance.update(
                            protocol_mode="counterfactual_cccv", is_counterfactual=True,
                            checkpoint_origin="counterfactual_simulated",
                            nominal_history_matched=False,
                            upstream_protocol_mode="counterfactual_cccv",
                            counterfactual_action_history=list(counterfactual_action_history),
                            beyond_registered_rpt500_domain=bool(rpt_cycle > 500),
                        )
                    on_full_charge_state({
                        "rpt_cycle": rpt_cycle,
                        "cell_id": cell_id,
                        "batch": dict(batch),
                        "solution": state,
                        "boundary": boundary,
                        "handoff": handoff,
                        "mechanical_lam_increment_mol": lam,
                        "provenance": checkpoint_provenance,
                        "model_time_s": result["completed_model_time_s"],
                        "seven_d_log10_values": tuple(
                            float(value) for value in log10_7d_parameters
                        ),
                        "sei_reference_thickness_m": float(
                            full_parameter_values["Initial SEI thickness [m]"]
                        ),
                        **({"anode_overhang_state": current_anode_overhang_state}
                           if anode_overhang_params is not None else {}),
                    })
                if batch["kind"] == "full_discharge" and batch["mode_c_rate"] == .1:
                    result["capacity_observation_record"] = attempt
                    if m1_reference_capacity_ah is not None and result["m1_gate"] is None:
                        from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps

                        q_capacity, _voltage, _concatenation = concatenate_cc_cv_discharge_steps(
                            solved["step_results"]
                        )
                        q_sim = float(q_capacity[-1] - q_capacity[0])
                        q_obs = float(m1_reference_capacity_ah)
                        error_mah_decimal = (
                            Decimal(str(q_sim)) - Decimal(str(q_obs))
                        ) * Decimal("1000")
                        error_mah = float(error_mah_decimal)
                        passed = abs(error_mah_decimal) < Decimal("5.0")
                        result["m1_gate"] = {
                            "status": "passed" if passed else "failed",
                            "q_sim_ah": q_sim,
                            "q_obs_ah": q_obs,
                            "e0_mAh": error_mah,
                            "threshold_mAh": 5.0,
                            "comparison": "abs(e0_mAh) < 5.0",
                            "m1_pass": passed,
                            "source": m1_reference_source,
                            "batch_index": int(batch["batch_index"]),
                            "batch_events": int(solved["completed_event_count"]),
                            "m1_only": m1_only,
                            "aging_cycles": 0,
                            "parameter_truth_available": False,
                            "verdict_emitted": False,
                        }
                        if not passed:
                            result["status"] = "m1_gate_failed"
                            publish(result)
                            return result
                        if m1_only:
                            result["status"] = "m1_only_complete"
                            publish(result)
                            return result
                publish(result)
            except Exception as exc:
                publish_jtot_atol_audit()
                result.update(status="rpt_execution_error", failure_message=f"{type(exc).__name__}: {exc}",
                              failure_traceback=traceback.format_exc())
                publish(result)
                return result
        try:
            result["pulse_diagnostics"] = _pulse_records(result["batches"], reference, observed)
            if result["completed_step_count"] != plan["step_count"]:
                raise ValueError("RPT required named step count differs")
        except Exception as exc:
            result.update(status="rpt_diagnostic_rejected", failure_message=f"{type(exc).__name__}: {exc}",
                          failure_traceback=traceback.format_exc())
            publish(result)
            return result
    completed_mode_rates = sorted({
        float(batch["mode_c_rate"])
        for batch in plan["batches"]
    })
    full_rpt_protocol_complete = completed_mode_rates == [0.1, 0.5]
    completion = {
        "cell_id": cell_id, "completed_cycle": rpt_cycle, "rpt_cycle": rpt_cycle,
        "completed_event": (
            f"rpt{rpt_cycle}_two_mode_protocol_complete"
            if full_rpt_protocol_complete
            else f"rpt{rpt_cycle}_partial_mode_protocol_complete"
        ),
        "full_rpt_protocol_complete": full_rpt_protocol_complete,
        "completed_mode_rates": completed_mode_rates,
        "next_m_cycle": (
            rpt_cycle + 1
            if full_rpt_protocol_complete
            and (rpt_cycle < 500 or incoming_protocol_mode == "counterfactual_cccv")
            else None
        ),
        "state_kind": "pybamm_solution", "protocol_code": history_code,
        "reference_id": reference["reference_id"], "source_matched": False,
        "expected_step_count": plan["step_count"], "completed_step_count": result["completed_step_count"],
        "expected_batch_count": plan["batch_count"], "completed_batch_count": result["accepted_batch_count"],
        "conditioned_prefix_not_simulated": anchor_at_0p1c_discharge,
        "scope": (
            f"conditioned_rpt{rpt_cycle}_tail"
            if anchor_at_0p1c_discharge
            else "full_nominal_rpt"
            if full_rpt_protocol_complete
            else f"partial_nominal_rpt{rpt_cycle}"
        ),
        "source": "joule_mj1_rpt.run_nominal_rpt",
        "material_volume_porosity_candidate": material_volume_porosity_candidate,
    }
    if thermal_config is not None:
        completion["thermal_config"] = dict(thermal_config)
    if incoming_protocol_mode == "nominal_cccv":
        completion["upstream_protocol_mode"] = "nominal_cccv"
        completion["incoming_protocol_code"] = history_code[
            min(max(rpt_cycle // 100 - 1, 0), len(history_code) - 1)
        ]
    elif incoming_protocol_mode == "counterfactual_cccv":
        completion.update(
            protocol_mode="counterfactual_cccv", is_counterfactual=True,
            checkpoint_origin="counterfactual_simulated", nominal_history_matched=False,
            upstream_protocol_mode="counterfactual_cccv",
            counterfactual_action_history=list(counterfactual_action_history),
            beyond_registered_rpt500_domain=bool(rpt_cycle > 500),
            rpt_cycle=rpt_cycle,
        )
    result.update(status="completed", full_rpt_protocol_complete=full_rpt_protocol_complete,
                  continuation_state_provenance=completion, continuation_solution=state,
                  final_boundary=boundary, final_handoff=handoff, mechanical_lam_increment_mol=lam)
    if thermal_config is not None:
        result["thermal_config"] = dict(thermal_config)
    if anode_overhang_params is not None:
        result["anode_overhang_state"] = current_anode_overhang_state
    publish(result)
    return result


# Compatibility entry; all cells share the implementation above.
run_cell_1_nominal_rpt = run_nominal_rpt

# --- Merged nominal RPT & protocol batch builders ---

from data_processing.mj1_raw_qv import validated_rpt_reference
SOURCE_PDF_SHA256 = "920b86c8bbac7e2ec2945a2ca007f9c4836619e557877d7df687c6f562bf1bcd"
NOMINAL_CAPACITY_AH = 3.5
TEMPERATURE_K = 298.15
CELL_1_STAGE_CODES = ("D", "M", "M", "M", "M")
FRESH_RPT_REFERENCE_ID = "cell_1_fresh_first_logged_voltage"
FRESH_RPT_REFERENCE_RELATIVE_PATH = "raw/relaxation data/F/RAW CSV/F_1.csv"
FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED = {
    "0.1C": list(range(1, 18)),
    "0.5C": list(range(18, 35)),
}
FIRST_CHARGE = {
    "M": (0.5, 3.8),
    "D": (2.0, 3.9),
    "H": (2.0, 4.0),
}


def _cc(phase: str, direction: str, c_rate: float, voltage_v: float) -> dict[str, Any]:
    return {
        "phase": phase,
        "control": "CC",
        "direction": direction,
        "c_rate": c_rate,
        "nominal_current_a": c_rate * NOMINAL_CAPACITY_AH,
        "until_voltage_v": voltage_v,
    }


def _cv(phase: str, direction: str, voltage_v: float, cutoff_c_rate: float) -> dict[str, Any]:
    return {
        "phase": phase,
        "control": "CV",
        "direction": direction,
        "voltage_v": voltage_v,
        "until_current_c_rate": cutoff_c_rate,
        "nominal_cutoff_current_a": cutoff_c_rate * NOMINAL_CAPACITY_AH,
    }


def cycle_step_list(protocol_code: str) -> list[dict[str, Any]]:
    """Return one published ageing cycle as an ordered, code-callable list.

    The paper specifies no rest duration between these six steps. No rest or
    exact elapsed time is added here.
    """
    if protocol_code not in FIRST_CHARGE:
        raise ValueError(f"unknown Joule MJ1 protocol {protocol_code!r}; expected M, D or H")
    return _two_stage_cycle_steps(*FIRST_CHARGE[protocol_code])


def _two_stage_cycle_steps(first_c_rate: float, first_voltage_v: float) -> list[dict[str, Any]]:
    return [
        _cc("CC1", "charge", first_c_rate, first_voltage_v),
        _cv("CV1", "charge", first_voltage_v, 0.1),
        _cc("CC2", "charge", 0.5, 4.2),
        _cv("CV2", "charge", 4.2, 0.05),
        _cc("discharge_CC", "discharge", 1.0, 2.5),
        _cv("discharge_CV", "discharge", 2.5, 0.1),
    ]


def continuous_action_cycle_step_list(
    action: ContinuousCCCVAction,
) -> list[dict[str, Any]]:
    """Build the six registered phases using the supplied C1/V1 coordinates."""
    if not isinstance(action, ContinuousCCCVAction):
        raise TypeError("action must be a ContinuousCCCVAction")
    return _two_stage_cycle_steps(action.c_rate, action.cutoff_voltage_v)


def cell_stage_list(
    protocol_code_history: str,
    cell_id: int,
    start_cycle: int = 1,
    end_cycle: int = 500,
) -> list[dict[str, Any]]:
    """Return generic cell stage blocks for a five-letter M/D/H history."""
    if (
        not isinstance(protocol_code_history, str)
        or len(protocol_code_history) != 5
        or any(code not in FIRST_CHARGE for code in protocol_code_history)
    ):
        raise ValueError("protocol_code_history must be five M/D/H codes")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if (
        isinstance(start_cycle, bool)
        or isinstance(end_cycle, bool)
        or not isinstance(start_cycle, int)
        or not isinstance(end_cycle, int)
        or not 1 <= start_cycle <= end_cycle <= 500
    ):
        raise ValueError("cycle range must satisfy 1 <= start_cycle <= end_cycle <= 500")
    blocks: list[dict[str, Any]] = []
    for stage_index, code in enumerate(protocol_code_history, start=1):
        published_first = 100 * (stage_index - 1) + 1
        published_last = 100 * stage_index
        first = max(start_cycle, published_first)
        last = min(end_cycle, published_last)
        if first > last:
            continue
        blocks.append(
            {
                "cell_id": cell_id,
                "stage_index": stage_index,
                "first_cycle": first,
                "last_cycle": last,
                "repeat_cycles": last - first + 1,
                "protocol_code": code,
                "temperature_k": TEMPERATURE_K,
                "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
                "provenance": "published_nominal_protocol_not_measured_waveform",
                "cycle_steps": cycle_step_list(code),
                "rpt_after_cycle": published_last if last == published_last else None,
            }
        )
    return blocks


def cell_1_stage_list(start_cycle: int = 1, end_cycle: int = 500) -> list[dict[str, Any]]:
    """Legacy wrapper for the registered cell-1 DMMMM history."""
    return cell_stage_list("DMMMM", 1, start_cycle=start_cycle, end_cycle=end_cycle)


def rpt_mode_list() -> list[dict[str, Any]]:
    """Return the two nominal pulse/RPT modes documented in Methods and S13.

    The SOC targets and rest/pulse durations are reported. This list is a
    protocol specification, not an executable ageing waveform: the source
    does not supply cell-specific target times or a measured full I(t).
    """
    targets = [40.0 + 2.5 * index for index in range(17)]
    modes = []
    for charge_c_rate, rest1_min, full_cv_cutoff in ((0.1, 10, 0.05), (0.5, 30, 0.2)):
        modes.append(
            {
                "charge_c_rate": charge_c_rate,
                "soc_targets_pct": list(targets),
                "rest_before_pulse_min": rest1_min,
                "pulse_direction": "discharge",
                "pulse_c_rate": 2.0,
                "pulse_duration_s": 10,
                "rest_after_pulse_min": 20,
                "full_charge_steps": [
                    _cc("RPT_charge_CC", "charge", charge_c_rate, 4.2),
                    _cv("RPT_charge_CV", "charge", 4.2, full_cv_cutoff),
                ],
                "full_discharge_steps": [
                    _cc("RPT_discharge_CC", "discharge", charge_c_rate, 2.5),
                    _cv("RPT_discharge_CV", "discharge", 2.5, full_cv_cutoff),
                ],
            }
        )
    return modes


def nominal_rpt_batch_plan(
    rpt_cycle: int,
    reference: Mapping[str, Any],
    *,
    anchor_at_0p1c_discharge: bool = False,
    mode_c_rates: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build ordered nominal RPT batches against an unverified voltage proxy.

    This is a pure protocol plan. It does not solve a model or promote the
    Fresh first-row voltage proxy to a verified controller stop event.
    """
    if (
        isinstance(rpt_cycle, bool)
        or not isinstance(rpt_cycle, int)
        or rpt_cycle < 0
    ):
        raise ValueError("rpt_cycle must be a non-negative integer")
    if not isinstance(anchor_at_0p1c_discharge, bool):
        raise ValueError("anchor_at_0p1c_discharge must be boolean")
    if mode_c_rates is None:
        selected_rates = None
    else:
        if isinstance(mode_c_rates, (str, bytes)):
            raise ValueError("mode_c_rates must contain registered RPT rates")
        selected_rates = tuple(float(rate) for rate in mode_c_rates)
        if not selected_rates or any(rate not in (0.1, 0.5) for rate in selected_rates):
            raise ValueError("mode_c_rates must contain only the registered 0.1C and 0.5C rates")
        if len(set(selected_rates)) != len(selected_rates):
            raise ValueError("mode_c_rates must not repeat an RPT rate")
        if anchor_at_0p1c_discharge and 0.1 not in selected_rates:
            raise ValueError("anchor_at_0p1c_discharge requires the 0.1C RPT mode")
    targets, charge_c_rates, reference_voltages = validated_rpt_reference(reference)
    modes = rpt_mode_list()
    partial_mode_measurement = selected_rates == (0.1,)
    batches: list[dict[str, Any]] = []

    def add_batch(
        mode_index: int,
        kind: str,
        soc_index: int | None,
        steps: list[dict[str, Any]],
    ) -> None:
        batches.append(
            {
                "rpt_cycle": rpt_cycle,
                "cell_id": reference["cell_id"],
                "history_code": reference["protocol_code"],
                "batch_index": len(batches),
                "mode_c_rate": float(charge_c_rates[mode_index]),
                "kind": kind,
                "soc_index": soc_index,
                "nominal_soc_target_pct": (
                    None if soc_index is None else float(targets[soc_index])
                ),
                "reference_id": reference["reference_id"],
                "measurement_only": partial_mode_measurement,
                "steps": steps,
            }
        )

    def full_steps(mode_index: int, kind: str) -> list[dict[str, Any]]:
        rate_tag = f"{charge_c_rates[mode_index]:g}".replace(".", "p") + "c"
        source_steps = modes[mode_index][f"{kind}_steps"]
        steps = []
        for step_index, source_step in enumerate(source_steps):
            step = dict(source_step)
            control_tag = step["control"].lower()
            step["phase"] = f"rpt{rpt_cycle}_{rate_tag}_{kind}_{control_tag}_{step_index:02d}"
            step["termination_kind"] = "event"
            steps.append(step)
        return steps

    for mode_index, mode in enumerate(modes):
        if selected_rates is not None and float(charge_c_rates[mode_index]) not in selected_rates:
            continue
        if anchor_at_0p1c_discharge and mode_index == 0:
            add_batch(
                mode_index,
                "full_discharge",
                None,
                full_steps(mode_index, "full_discharge"),
            )
            continue

        rate_tag = f"{charge_c_rates[mode_index]:g}".replace(".", "p") + "c"
        for soc_index, target in enumerate(targets):
            prefix = f"rpt{rpt_cycle}_{rate_tag}_soc_{soc_index:02d}"
            charge_step = _cc(
                f"{prefix}_charge_to_reference_voltage",
                "charge",
                float(charge_c_rates[mode_index]),
                float(reference_voltages[mode_index, soc_index]),
            )
            charge_step["termination_kind"] = "event"
            pulse_step = {
                "phase": f"{prefix}_pulse_2c_discharge",
                "control": "CC",
                "direction": "discharge",
                "c_rate": mode["pulse_c_rate"],
                "nominal_current_a": mode["pulse_c_rate"] * NOMINAL_CAPACITY_AH,
                "termination_kind": "duration",
                "duration_s": mode["pulse_duration_s"],
            }
            steps = [
                charge_step,
                {
                    "phase": f"{prefix}_rest1",
                    "control": "REST",
                    "direction": "rest",
                    "termination_kind": "duration",
                    "duration_s": mode["rest_before_pulse_min"] * 60,
                },
                pulse_step,
                {
                    "phase": f"{prefix}_rest2",
                    "control": "REST",
                    "direction": "rest",
                    "termination_kind": "duration",
                    "duration_s": mode["rest_after_pulse_min"] * 60,
                },
            ]
            add_batch(mode_index, "pulse_point", soc_index, steps)

        add_batch(mode_index, "full_charge", None, full_steps(mode_index, "full_charge"))
        add_batch(mode_index, "full_discharge", None, full_steps(mode_index, "full_discharge"))

    return {
        "rpt_cycle": rpt_cycle,
        "reference_id": reference["reference_id"],
        "reference_source": dict(reference["source"]),
        "anchor_at_0p1c_discharge": anchor_at_0p1c_discharge,
        "source_matched": False,
        "controller_stop_event_verified": False,
        "batch_count": len(batches),
        "step_count": sum(len(batch["steps"]) for batch in batches),
        "selected_mode_rates": (
            [float(rate) for rate in charge_c_rates]
            if selected_rates is None
            else [float(rate) for rate in selected_rates]
        ),
        "batches": batches,
    }


def pybamm_rpt_pulse_steps(preparation_charge_c_rate: float) -> list[Any]:
    """Build one nominal rest–2C pulse–rest triplet from a supplied SOC state.

    The caller must provide a physically qualified state at one actual cell
    SOC target before the first rest. This only expresses the published
    protocol; it does not identify the raw CSV's first selected pulse-row
    elapsed time or reconstruct the source's preceding charge history.
    """
    import pybamm

    modes = [
        mode for mode in rpt_mode_list()
        if mode["charge_c_rate"] == preparation_charge_c_rate
    ]
    if len(modes) != 1:
        raise ValueError("RPT pulse preparation rate must be the registered 0.1C or 0.5C")
    mode = modes[0]
    return [
        pybamm.step.rest(
            duration=f"{mode['rest_before_pulse_min']} minutes",
            description="RPT_rest_before_pulse",
            tags=["RPT_rest_before_pulse"],
            skip_ok=False,
        ),
        pybamm.step.c_rate(
            mode["pulse_c_rate"],
            duration=f"{mode['pulse_duration_s']} seconds",
            description="RPT_2C_discharge_pulse",
            tags=["RPT_2C_discharge_pulse"],
            direction="discharge",
            skip_ok=False,
        ),
        pybamm.step.rest(
            duration=f"{mode['rest_after_pulse_min']} minutes",
            description="RPT_rest_after_pulse",
            tags=["RPT_rest_after_pulse"],
            skip_ok=False,
        ),
    ]


_RPT_BATCH_TAIL_PHASES = ("full_charge", "full_discharge")

def rebuild_boundary_and_handoff(
    record: dict[str, Any],
) -> tuple[AccessibleDomainBoundary, WettedDomainHandoff]:
    """Rebuild the already accepted next boundary without applying a remap."""
    transition = record["boundary_update"]
    if transition.get("accepted") is not True:
        raise ValueError("checkpoint boundary update is not accepted")
    state = transition["state"]
    boundary = AccessibleDomainBoundary(
        state["accessible_fraction"],
        state["dry_pore_volume_m3"],
        DryoutBoundary(**state["local"]),
        SolidLithiumInventory(**state["dry_solid_increment"]),
    )
    handoff = WettedDomainHandoff(
        transition["diagnostics"]["old_accessible_fraction"],
        boundary.accessible_fraction,
        transition["source_dfn_end_liquid_lithium_mol"],
        transition["target_mixed_liquid_lithium_mol"],
        boundary.local.pore_volume_m3,
        SolidLithiumInventory(**transition["solid_transfer"]["wetted"]),
    )
    overhang = record.get("anode_overhang")
    identity = overhang.get("identity_handoff") if isinstance(overhang, Mapping) else None
    if isinstance(identity, Mapping):
        handoff = WettedDomainHandoff(
            source_fraction=identity["source_fraction"],
            target_fraction=identity["target_fraction"],
            source_liquid_lithium_mol=identity["source_liquid_lithium_mol"],
            target_liquid_lithium_mol=identity["target_liquid_lithium_mol"],
            target_pore_volume_m3=identity["target_pore_volume_m3"],
            target_solid_lithium=SolidLithiumInventory(**identity["target_solid_lithium"]),
        )
    return boundary, handoff



def _validate_rpt_batch_record(
    record: dict[str, Any], forward: dict[str, Any], completed_cycle: int,
    *, cell_id: int = 1, history_code: str = PROTOCOL_CODE,
) -> str:
    if (
        forward.get("scope") != "single_rpt_batch"
        or forward.get("full_rpt_protocol_complete") is not False
        or record.get("scope", "single_rpt_batch") != "single_rpt_batch"
        or record.get("full_rpt_protocol_complete", False) is not False
    ):
        raise ValueError("RPT batch full_rpt_protocol_complete must remain false and scope single_rpt_batch")
    batch = record.get("batch")
    forward_batch = forward.get("batch")
    if forward_batch is not None and forward_batch != batch:
        raise ValueError("coupled record and parent forward batch steps or metadata differ")
    if not isinstance(batch, dict):
        raise ValueError("coupled RPT record is missing its batch metadata")
    batch_index = batch.get("batch_index")
    mode = batch.get("mode_c_rate")
    kind = batch.get("kind")
    reference_id = batch.get("reference_id")
    steps = batch.get("steps")
    if (
        isinstance(batch_index, bool)
        or not isinstance(batch_index, int)
        or batch_index < 0
        or isinstance(mode, bool)
        or not isinstance(mode, Real)
        or not math.isfinite(float(mode))
        or float(mode) <= 0
        or not isinstance(kind, str)
        or not kind.strip()
        or not isinstance(reference_id, str)
        or not reference_id.strip()
        or not isinstance(steps, list)
        or len(steps) not in (2, 4)
        or any(
            not isinstance(step, dict)
            or not isinstance(step.get("phase"), str)
            or not step["phase"].strip()
            for step in steps
        )
        or len({step["phase"] for step in steps}) != len(steps)
    ):
        raise ValueError("RPT batch metadata identity or step list is invalid")
    step_results = forward.get("step_results")
    phases = [step["phase"] for step in steps]
    if (
        forward.get("completed_event_count") != len(steps)
        or forward.get("all_named_events_completed") is not True
        or not isinstance(step_results, list)
        or len(step_results) != len(steps)
        or any(not isinstance(step, dict) for step in step_results)
        or [step.get("phase") for step in step_results] != phases
        or any(step.get("event_completed") is not True for step in step_results)
    ):
        raise ValueError("RPT batch steps differ from parent forward event evidence")
    provenance = forward.get("continuation_state_provenance")
    if (
        not isinstance(provenance, dict)
        or provenance.get("cell_id") != cell_id
        or provenance.get("rpt_cycle") != completed_cycle
        or provenance.get("completed_event") != f"rpt{completed_cycle}_batch_complete"
        or provenance.get("protocol_code") != history_code
        or provenance.get("state_kind") != "pybamm_solution"
        or not isinstance(provenance.get("source"), str)
        or not provenance["source"].strip()
        or provenance.get("batch_index") != batch_index
        or provenance.get("mode_c_rate") != float(mode)
        or provenance.get("kind") != kind
        or provenance.get("reference_id") != reference_id
        or provenance.get("source_matched") is not False
        or "next_m_cycle" not in provenance
        or provenance.get("next_m_cycle") is not None
    ):
        raise ValueError("RPT batch continuation provenance or next_m_cycle differs")
    return "protocol_batch"
