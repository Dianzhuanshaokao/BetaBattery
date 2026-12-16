"""Strictly opt-in Issue #38 Track A thermal and reversible-plating study.

This module owns the clean cell-8 RPT100 rebuild, verified-anchor handoff,
short convergence probe, and Wave 1A verification runs. The normal 25 °C
isothermal forward path remains the project default; thermal parameters are
passed only by the Track A runner. Wave 1B is exposed as a single-arm run so
each paired arm can start from the same accepted native RPT100 parent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np


CONTRACT_DIGEST = "fnv1a64-utf16:d7dbdfad9fac1861"
RUN_ID = "f2302cf90fea83ef9c6a3de9bb2db4c2"
ROUND = 2
CELL_ID = 8
RPT_CYCLE = 100
SEED_11D = 3811
SEED_CANDIDATE_COUNT = 32
REFERENCE_TEMPERATURE_K = 298.15
GAS_CONSTANT_J_MOL_K = 8.31446261815324
FARADAY_C_MOL = 96485.33212
HEAT_CAPACITY_J_K = 42.1
CELL_VOLUME_M3 = 1.65e-5
COOLING_AREA_M2 = 4.18e-3
HEAT_TRANSFER_COEFFICIENT_W_M2_K = 28.0
LIQUID_LITHIUM_CONCENTRATION_MOL_M3 = 1200.0
LIQUID_EC_CONCENTRATION_MOL_M3 = 4541.0
LI_CLOSURE_LIMIT_MOL = 1e-12
RAW_PORE_VOLUME_LIMIT_M3 = 0.0
P1_AXIS_INDEX = 3
P1_AXIS_NAME = "plating_rate_constant"
PURE_PRIOR_SOURCE_KIND = "pure_synthetic_11d_prior_draw"
CONDITIONED_BRACKET_SOURCE_KIND = "observation_conditioned_stoichiometry_bracket"
VERIFIED_CCCV_ANCHOR_SOURCE_KIND = "worker_b_verified_cccv_m1_anchor"
_LUMPED_THERMAL_MODEL_OPTIONS = {
    "thermal": "lumped",
    "use lumped thermal capacity": "true",
}
BENCHMARK_REVERSIBLE_PLATED_LI_MOL = (6.34e-4, 2.05e-3)
QUALITY_FLAGS = {
    "parameter_truth_available": False,
    "verdict_emitted": False,
    "release_ready": False,
    "exact_waveform_match": False,
}

ACTIVATION_ENERGIES_J_MOL = {
    "Negative electrode diffusivity [m2.s-1]": 42_770.0,
    "Positive electrode diffusivity [m2.s-1]": 18_550.0,
    "Negative electrode exchange-current density [A.m-2]": 35_000.0,
    "Positive electrode exchange-current density [A.m-2]": 17_800.0,
    "Electrolyte diffusivity [m2.s-1]": 34_000.0,
    "Electrolyte conductivity [S.m-1]": 34_000.0,
}

PLATING_JV_VARIABLE = (
    "X-averaged negative electrode lithium plating volumetric "
    "interfacial current density [A.m-3]"
)
PLATING_ETA_VARIABLE = (
    "X-averaged negative electrode lithium plating reaction overpotential [V]"
)
PLATING_PHI_VARIABLE = "Negative electrode surface potential difference [V]"
PLATING_SEI_ETA_VARIABLE = "Negative electrode SEI film overpotential [V]"
TEMPERATURE_VARIABLE = "Volume-averaged cell temperature [K]"
HEAT_GENERATION_VARIABLE = "Volume-averaged total heating [W.m-3]"
HEAT_CONTACT_VARIABLE = "Lumped contact resistance heating [W.m-3]"
HEAT_COOLING_VARIABLE = "Surface total cooling [W.m-3]"
HEAT_VOLUME_VARIABLE = "Cell thermal volume [m3]"


def lumped_thermal_config(
    *, heat_transfer_coefficient_w_m2_k: float = HEAT_TRANSFER_COEFFICIENT_W_M2_K,
    activation_energies_j_mol: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Return the frozen thermal transfer hypothesis in model-ready units."""
    energies = dict(
        ACTIVATION_ENERGIES_J_MOL
        if activation_energies_j_mol is None
        else activation_energies_j_mol
    )
    if set(energies) != set(ACTIVATION_ENERGIES_J_MOL):
        raise ValueError("thermal activation-energy keys differ from the frozen six-function contract")
    for name, raw in energies.items():
        if isinstance(raw, (bool, np.bool_)):
            raise TypeError(f"activation energy {name!r} must be a finite nonnegative scalar")
        value = float(raw)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"activation energy {name!r} must be finite and nonnegative")
        energies[name] = value
    h = float(heat_transfer_coefficient_w_m2_k)
    if not math.isfinite(h) or h <= 0:
        raise ValueError("heat_transfer_coefficient_w_m2_k must be positive and finite")
    return {
        "cell_heat_capacity_j_k": HEAT_CAPACITY_J_K,
        "cell_volume_m3": CELL_VOLUME_M3,
        "cooling_area_m2": COOLING_AREA_M2,
        "heat_transfer_coefficient_w_m2_k": h,
        "ambient_temperature_k": REFERENCE_TEMPERATURE_K,
        "activation_energies_j_mol": energies,
        # PyBaMM's 0D lumped thermal closure still references collector
        # thicknesses while forming Q_av. Their heat contribution is exactly
        # absent from this 0D closure, so zero thickness keeps L == L_x and
        # avoids introducing an unregistered foil geometry assumption.
        "current_collector_ohmic_heating_excluded_0d_lumped": True,
        "negative_current_collector_thickness_m": 0.0,
        "positive_current_collector_thickness_m": 0.0,
        "current_collector_ohmic_heating_upper_bound_w_at_1c": 1.0e-10,
    }


def arrhenius_factor(
    temperature_k: float,
    activation_energy_j_mol: float,
    *,
    reference_temperature_k: float = REFERENCE_TEMPERATURE_K,
) -> float:
    """Evaluate exp[-Ea/R (1/T - 1/Tref)] with no clipping."""
    temperature = float(temperature_k)
    reference = float(reference_temperature_k)
    energy = float(activation_energy_j_mol)
    if not all(math.isfinite(value) for value in (temperature, reference, energy)):
        raise ValueError("Arrhenius inputs must be finite")
    if temperature <= 0 or reference <= 0 or energy < 0:
        raise ValueError("Arrhenius temperatures must be positive and activation energy nonnegative")
    return math.exp(-energy / GAS_CONSTANT_J_MOL_K * (1.0 / temperature - 1.0 / reference))


def p1_plating_perturbation(
    p0_log10: Sequence[float],
    *,
    prior_specs: Sequence[Any],
) -> tuple[float, ...]:
    """Change only registered coordinate four to its upper bound."""
    values = np.asarray(p0_log10, dtype=np.float64)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("P0 must contain seven finite registered log10 coordinates")
    if len(prior_specs) != 7 or getattr(prior_specs[P1_AXIS_INDEX], "name", None) != P1_AXIS_NAME:
        raise ValueError("registered plating coordinate identity/order changed")
    p1 = values.copy()
    p1[P1_AXIS_INDEX] = float(prior_specs[P1_AXIS_INDEX].upper)
    changed = np.flatnonzero(p1 != values)
    if not np.array_equal(changed, np.asarray([P1_AXIS_INDEX])):
        raise RuntimeError("P1 must perturb only the registered plating-rate coordinate")
    return tuple(float(value) for value in p1)


def verify_p1_fork_isolation(
    *,
    parent_solution,
    parent_native_y_before: Any,
    parent_boundary_before: Mapping[str, Any],
    parent_handoff_before: Mapping[str, Any],
    parent_boundary_after: Mapping[str, Any],
    parent_handoff_after: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a P1 branch left its P0 native state and inventories untouched."""
    before = np.asarray(parent_native_y_before, dtype=np.float64)
    after = np.asarray(parent_solution.last_state.y, dtype=np.float64)
    if before.shape != after.shape:
        raise ValueError("parent P0 native state shape changed across P1 fork")
    max_difference = float(np.max(np.abs(before - after))) if before.size else 0.0
    boundary_same = _json_value(parent_boundary_before) == _json_value(parent_boundary_after)
    handoff_same = _json_value(parent_handoff_before) == _json_value(parent_handoff_after)
    return {
        "parent_native_state_max_abs_difference": max_difference,
        "parent_native_state_exactly_equal": bool(np.array_equal(before, after)),
        "parent_boundary_inventories_unchanged": bool(boundary_same),
        "parent_handoff_inventories_unchanged": bool(handoff_same),
        "p1_fork_isolated": bool(
            np.array_equal(before, after) and boundary_same and handoff_same
        ),
    }


def resolve_cell8_input_path(data_root: str | Path, path: str | Path) -> Path:
    """Pre-open allowlist for cell-8 RPT100–500 and retention inputs."""
    root = Path(data_root).expanduser().resolve(strict=True)
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise PermissionError("cell-8 input resolves outside BETABATTERY_DATA_DIR")
    relative = resolved.relative_to(root)
    parts = relative.parts
    is_cell8_observation = (
        len(parts) >= 4
        and parts[0:2] == ("LG_MJ1", "observations")
        and parts[2] == "cell_8"
        and parts[3] in {"rpt_100", "rpt_200", "rpt_300", "rpt_400", "rpt_500"}
        and parts[4:] == ("observation_qv.npy",)
    )
    is_cell8_fresh_proxy = (
        len(parts) >= 4
        and parts[0:3] == ("LG_MJ1", "raw", "relaxation data")
        and parts[-1] == "F_8.csv"
    )
    is_retention_table = parts == (
        "LG_MJ1", "raw", "retention", "Retention.csv"
    )
    # Also reject a symlink whose resolved path lies in another cell directory,
    # even if the symlink itself is placed under the cell-8 allowlist.
    if not (is_cell8_observation or is_cell8_fresh_proxy or is_retention_table):
        raise PermissionError(f"input path is outside the cell-8 Track A allowlist: {relative}")
    if any(part in {"cell_9", "cell_13", "cell_21", "cell_69", "cell_77", "cell_80"} for part in parts):
        raise PermissionError("sealed or non-cell-8 dataset path rejected before open")
    return resolved


def load_cell8_rpt100_qv(data_root: str | Path) -> tuple[np.ndarray, Path]:
    """Open only the encoded cell-8 RPT100 Q-V observation after allowlisting."""
    root = Path(data_root).expanduser().resolve(strict=True)
    path = resolve_cell8_input_path(
        root, root / "LG_MJ1/observations/cell_8/rpt_100/observation_qv.npy"
    )
    values = np.load(path, allow_pickle=False)
    if values.dtype != np.float32 or values.shape != (100, 2) or not np.isfinite(values).all():
        raise ValueError("cell-8 RPT100 observation must be finite float32 (100, 2)")
    return values, path


def load_cell8_wave1b_observations(data_root: str | Path) -> dict[str, Any]:
    """Load only cell-8 cycle capacities and RPT200–500 Q-V observations."""
    import csv

    root = Path(data_root).expanduser().resolve(strict=True)
    retention_path = resolve_cell8_input_path(
        root, root / "LG_MJ1/raw/retention/Retention.csv"
    )
    with retention_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError("cell-8 retention table is empty")
        columns = [index for index, value in enumerate(header) if value.strip() == "8"]
        if len(columns) != 1:
            raise ValueError("cell-8 retention table must have exactly one column labelled 8")
        cell_column = columns[0]
        action_row = next(reader, None)
        if action_row is None or not action_row or action_row[0].strip() != "CYC":
            raise ValueError("cell-8 retention table lacks the CYC/action-history row")
        history_code = action_row[cell_column].strip()
        if history_code != "DMMHD":
            raise ValueError(
                f"cell-8 protocol history must remain the registered DMMHD, got {history_code!r}"
            )
        observed_cycle_capacity_ah: dict[int, float | None] = {}
        seen: set[int] = set()
        for row in reader:
            if not row or not row[0].strip():
                continue
            try:
                cycle = int(row[0].strip())
            except ValueError:
                continue
            if not 200 <= cycle <= 500:
                continue
            if cycle in seen:
                raise ValueError(f"cell-8 retention table has duplicate cycle {cycle}")
            seen.add(cycle)
            if cell_column >= len(row):
                observed_cycle_capacity_ah[cycle] = None
                continue
            token = row[cell_column].strip()
            try:
                value = float(token)
            except ValueError:
                observed_cycle_capacity_ah[cycle] = None
                continue
            observed_cycle_capacity_ah[cycle] = (
                value if math.isfinite(value) and value > 0.0 else None
            )

    rpt_qv: dict[int, dict[str, Any]] = {}
    for cycle in (200, 300, 400, 500):
        path = resolve_cell8_input_path(
            root,
            root / f"LG_MJ1/observations/cell_8/rpt_{cycle}/observation_qv.npy",
        )
        values = np.load(path, allow_pickle=False)
        if values.dtype != np.float32 or values.shape != (100, 2) or not np.isfinite(values).all():
            raise ValueError(f"cell-8 RPT{cycle} observation must be finite float32 (100, 2)")
        rpt_qv[cycle] = {
            "capacity_ah": float(values[-1, 0]) * 3.5,
            "q_v": values,
            "source_path": str(path),
        }
    return {
        "cell_id": CELL_ID,
        "history_code": history_code,
        "retention_source_path": str(retention_path),
        "retention_capacity_protocol": "Joule Retention.csv cycle-level observed capacity; no measured current or event waveform inferred",
        "observed_cycle_capacity_ah": observed_cycle_capacity_ah,
        "rpt_qv": rpt_qv,
        "provenance": {
            "cell8_rpt200_to_500_observations_read": True,
            "test48_read": False,
            "sealed_six_cells_read": False,
            "sac_read": False,
            **dict(QUALITY_FLAGS),
        },
    }


def load_cell8_fresh_reference(data_root: str | Path, *, protocol_code: str = "DMMMM") -> dict[str, Any]:
    """Load the registered cell-8 first-row voltage proxy after the same guard."""
    import csv

    root = Path(data_root).expanduser().resolve(strict=True)
    path = resolve_cell8_input_path(
        root, root / "LG_MJ1/raw/relaxation data/F/RAW CSV/F_8.csv"
    )
    with path.open(newline="", encoding="utf-8-sig") as stream:
        row = next(csv.reader(stream))
    if len(row) < 35:
        raise ValueError("cell-8 Fresh first-row proxy has fewer than 34 registered voltage fields")
    voltages = np.asarray(
        [[float(value) for value in row[1:18]], [float(value) for value in row[18:35]]],
        dtype=np.float64,
    )
    if not np.isfinite(voltages).all() or np.any(np.diff(voltages, axis=1) <= 0):
        raise ValueError("cell-8 Fresh first-row voltage proxy is invalid")
    if np.any((voltages < 2.5) | (voltages > 4.2)):
        raise ValueError("cell-8 Fresh first-row voltage proxy is outside 2.5–4.2 V")
    from data_processing.mj1_raw_qv import FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED

    reference = {
        "cell_id": CELL_ID,
        "protocol_code": str(protocol_code),
        "reference_id": "cell_8_fresh_first_logged_voltage",
        "nominal_soc_targets_pct": np.arange(40.0, 80.1, 2.5),
        "charge_c_rates": np.asarray([0.1, 0.5]),
        "reference_voltage_v": voltages,
        "source": {
            "relative_path": "raw/relaxation data/F/RAW CSV/F_8.csv",
            "row_zero_based": 0,
            "columns_zero_based_by_mode": dict(FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED),
        },
        "source_matched": False,
        "controller_stop_event_verified": False,
    }
    from data_processing.mj1_raw_qv import validated_rpt_reference

    validated_rpt_reference(reference)
    return reference


def initial_liquid_inventory_ledger(
    *,
    actual_pore_volume_m3: float,
    actual_liquid_lithium_mol: float,
    nominal_reservoir: Mapping[str, Any],
) -> dict[str, Any]:
    """Separate actual DFN initial liquid amounts from nominal reservoir values."""
    pore = float(actual_pore_volume_m3)
    lithium = float(actual_liquid_lithium_mol)
    if not math.isfinite(pore) or pore <= 0 or not math.isfinite(lithium) or lithium < 0:
        raise ValueError("actual DFN pore volume and liquid lithium must be finite and physical")
    ec = LIQUID_EC_CONCENTRATION_MOL_M3 * pore
    nominal_volume = float(nominal_reservoir["jelly_roll_electrolyte_volume_m3"])
    nominal_li = float(nominal_reservoir["jelly_roll_lithium_mol"])
    nominal_ec = float(nominal_reservoir["jelly_roll_ec_mol"])
    return {
        "provenance": "DFN native initial material-volume porosity state; not cycle loss or reversible recovery",
        "definition": "initial_state_definition_difference",
        "formulas": {
            "actual_pore_volume_m3": "integral(eps_e(x) dV) over the full accessible domain once",
            "actual_liquid_lithium_mol": "integral(eps_e(x) * c_e,Li(x) dV) over the full accessible domain once",
            "actual_liquid_ec_mol": "4541 mol/m3 * actual_pore_volume_m3",
            "nominal_config_li_mol": "1200 mol/m3 * configs.jelly_roll_electrolyte_volume_m3",
            "nominal_config_ec_mol": "4541 mol/m3 * configs.jelly_roll_electrolyte_volume_m3",
            "double_multiplication_of_wetted_fraction": False,
        },
        "nominal_config": {
            "jelly_roll_electrolyte_volume_m3": nominal_volume,
            "jelly_roll_lithium_mol": nominal_li,
            "jelly_roll_ec_mol": nominal_ec,
            "external_reservoir_volume_m3": float(nominal_reservoir["external_reservoir_volume_m3"]),
            "external_reservoir_lithium_mol": float(nominal_reservoir["external_reservoir_lithium_mol"]),
            "external_reservoir_ec_mol": float(nominal_reservoir["external_reservoir_ec_mol"]),
        },
        "actual_dfn_initial_state": {
            "pore_volume_m3": pore,
            "liquid_lithium_mol": lithium,
            "liquid_ec_mol": ec,
            "li_concentration_mol_m3": lithium / pore,
            "ec_concentration_mol_m3": LIQUID_EC_CONCENTRATION_MOL_M3,
        },
        "initial_state_definition_difference": {
            "pore_volume_m3": pore - nominal_volume,
            "liquid_lithium_mol": lithium - nominal_li,
            "liquid_ec_mol": ec - nominal_ec,
        },
        "raw_signed_delta_unrounded": {
            "pore_volume_m3": float(pore - nominal_volume),
            "liquid_lithium_mol": float(lithium - nominal_li),
            "liquid_ec_mol": float(ec - nominal_ec),
        },
    }


def validate_initial_liquid_integral_against_nominal_pore(
    *,
    direct_liquid_lithium_mol: float,
    nominal_wet_pore_volume_m3: float,
    concentration_mol_m3: float = LIQUID_LITHIUM_CONCENTRATION_MOL_M3,
) -> dict[str, Any]:
    """Gate the native eps_e*c_e integral against the registered initial pore pool."""
    lithium = float(direct_liquid_lithium_mol)
    pore = float(nominal_wet_pore_volume_m3)
    concentration = float(concentration_mol_m3)
    if (
        not all(math.isfinite(value) for value in (lithium, pore, concentration))
        or lithium < 0
        or pore <= 0
        or concentration <= 0
    ):
        raise ValueError("initial liquid inventory comparison requires physical finite values")
    expected = concentration * pore
    residual = lithium - expected
    return {
        "direct_liquid_lithium_integral_mol": lithium,
        "registered_concentration_mol_m3": concentration,
        "nominal_wet_pore_volume_m3": pore,
        "expected_initial_liquid_lithium_mol": expected,
        "raw_initial_state_definition_difference_mol": residual,
        "strict_tolerance_mol": 1e-12,
        "matches_nominal_1200_mol_m3_times_initial_wet_pore": bool(abs(residual) < 1e-12),
        "wetted_fraction_applied_more_than_once": False,
    }


def strict_conservation_gates(
    *,
    lithium_residuals_mol: Sequence[float],
    pore_residuals_m3: Sequence[float],
) -> dict[str, Any]:
    """Apply unrounded per-handoff lithium and exact pore-volume gates."""
    li = np.asarray(lithium_residuals_mol, dtype=np.float64)
    pore = np.asarray(pore_residuals_m3, dtype=np.float64)
    if li.size == 0 or pore.size == 0 or not np.isfinite(li).all() or not np.isfinite(pore).all():
        raise ValueError("conservation gates require nonempty finite residual sequences")
    max_li = float(np.max(np.abs(li)))
    max_pore = float(np.max(np.abs(pore)))
    return {
        "per_pool_and_total_lithium_limit_mol": LI_CLOSURE_LIMIT_MOL,
        "max_abs_lithium_residual_mol": max_li,
        "lithium_closure_passed": bool(max_li < LI_CLOSURE_LIMIT_MOL),
        "raw_pore_volume_residuals_m3": [float(value) for value in pore],
        "raw_max_abs_pore_volume_residual_m3": max_pore,
        "pore_exact_zero_passed": bool(np.all(pore == RAW_PORE_VOLUME_LIMIT_M3)),
        "pore_abs_below_1e_15_diagnostic": bool(max_pore < 1e-15),
        "pore_residuals_rounded_or_truncated": False,
    }


def _lithium_residuals_for_conservation_gate(
    lithium_residuals_mol: Sequence[float],
    flux_residuals_mol: Sequence[float],
    *,
    flux_is_hard_gate: bool,
) -> list[float]:
    """Keep posthoc per-pool quadrature out of hard gates unless ODE-registered."""
    lithium = [float(value) for value in lithium_residuals_mol]
    if not flux_is_hard_gate:
        return lithium
    return [*lithium, *(float(value) for value in flux_residuals_mol)]


def validate_ai2020_clean_tail(
    result: Mapping[str, Any],
    *,
    expected_batch_count: int = 20,
    expected_step_count: int = 74,
) -> dict[str, Any]:
    """Standalone Track A validator for the opt-in Ai2020 material-volume tail."""
    if not isinstance(result, Mapping):
        raise TypeError("clean-tail result must be a mapping")
    material_candidate = result.get("material_volume_porosity_candidate")
    if material_candidate is not True:
        raise ValueError("clean tail must use material_volume_porosity_candidate=True")
    completion = result.get("continuation_state_provenance")
    if not isinstance(completion, Mapping):
        raise ValueError("clean tail has no continuation provenance")
    if (
        completion.get("rpt_cycle") != 100
        or completion.get("completed_event") != "rpt100_two_mode_protocol_complete"
        or completion.get("full_rpt_protocol_complete") is not True
        or completion.get("conditioned_prefix_not_simulated") is not True
        or completion.get("scope") != "conditioned_rpt100_tail"
        or completion.get("expected_batch_count") != expected_batch_count
        or completion.get("completed_batch_count") != expected_batch_count
        or completion.get("expected_step_count") != expected_step_count
        or completion.get("completed_step_count") != expected_step_count
    ):
        raise ValueError("clean tail does not meet the anchored RPT100 20-batch/74-step contract")
    provenance = result.get("candidate_provenance")
    if isinstance(provenance, Mapping):
        forbidden = (
            provenance.get("source_checkpoint")
            or provenance.get("posterior_sha256")
            or provenance.get("source_kind") in {"p1_02", "counterfactual_checkpoint", "posterior"}
        )
        if forbidden:
            raise ValueError("clean RPT100 tail cannot reuse archived checkpoint/posterior state")
    return {
        "status": "validated",
        "rpt_cycle": 100,
        "completed_batch_count": expected_batch_count,
        "completed_step_count": expected_step_count,
        "conditioned_prefix_not_simulated": True,
        "material_volume_porosity_candidate": True,
        "source_posterior_reused": False,
        "counterfactual_checkpoint_reused": False,
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return _json_value(asdict(value))
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def atomic_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Publish one JSON artifact using a sibling pending file and atomic replace."""
    target = Path(path).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"refusing to overwrite Issue #38 artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.pending")
    pending.write_text(
        json.dumps(_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, target)
    return target


def load_json_object(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class CandidateScreenResult:
    candidate_index: int
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_11d: tuple[float, ...]
    status: str
    q_sim_ah: float | None
    q_obs_ah: float
    capacity_error_mah: float | None
    qv_rmse_v: float | None
    whole_cell_lithium_residual_mol: float | None
    pore_volume_residual_m3: float | None
    solver_error: str | None


def _interpolate_model_qv(step_results: Sequence[Mapping[str, Any]], observed_qv: np.ndarray) -> tuple[float, float, float]:
    from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps

    q_model, v_model, _ = concatenate_cc_cv_discharge_steps(step_results)
    q_model = np.asarray(q_model, dtype=np.float64).reshape(-1)
    v_model = np.asarray(v_model, dtype=np.float64).reshape(-1)
    q_observed = np.asarray(observed_qv[:, 0], dtype=np.float64) * 3.5
    v_observed = np.asarray(observed_qv[:, 1], dtype=np.float64) * 1.7 + 2.5
    q_obs = float(q_observed[-1])
    q_model_shifted = q_model - q_model[0]
    grid = np.linspace(0.0, q_obs, observed_qv.shape[0])
    predicted = np.interp(grid, q_model_shifted, v_model)
    rmse = float(np.sqrt(np.mean((predicted - v_observed) ** 2)))
    q_sim = float(q_model_shifted[-1])
    error_mah = float((q_sim - q_obs) * 1000.0)
    return q_sim, error_mah, rmse


def _zero_solid_inventory():
    from cccv_simulation.wetted_domain import SolidLithiumInventory

    return SolidLithiumInventory(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _candidate_parameter_bundle(
    *,
    coordinates: Sequence[float],
    prior_config: Mapping[str, Any],
    mech_config: Mapping[str, Any],
    p0_log10: Sequence[float],
):
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_7d.fixed_parameters import (
        CellRPT11DDraw,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        RPT100_PARAMETER_SEMANTICS,
        _EXPECTED_11D_CONFIG_NAMES,
        _EXPECTED_11D_NAMES,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )
    from identification_7d.fixed_parameters import PyBaMMFunctionHypothesis
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    decoded = decode_endpoint_11d_candidate(coordinates, prior_config=prior_config)
    ordered_physical = _fixed_draw_physical_vector(
        decoded.parameter_names,
        decoded.physical_parameters_by_name,
        expected_config_names=_EXPECTED_11D_CONFIG_NAMES,
    )
    draw = CellRPT11DDraw(
        draw_index=0,
        draw_count=1,
        parameter_names=_EXPECTED_11D_NAMES,
        physical_values=ordered_physical,
        cell_id=CELL_ID,
        rpt_cycle=RPT_CYCLE,
        parameter_semantics=RPT100_PARAMETER_SEMANTICS,
        source_member="synthetic_sample_prior_seed_3811",
        posterior_sha256=None,
        observation_sha256=None,
        training_manifest_sha256=None,
    )
    mechanism = RPT100MechanisticInitialState(
        **mech_config["mechanistic_state"]["values"],
        source_status=mech_config["mechanistic_state"]["source_status"],
        field_provenance=mech_config["mechanistic_state"]["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **mech_config["reservoir_state"]["values"],
        source_status=mech_config["reservoir_state"]["source_status"],
        field_provenance=mech_config["reservoir_state"]["field_provenance"],
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=(
                "Issue #38 frozen clean RPT100 transfer candidate under the registered "
                "cell configuration; no 11D/7D posterior or archived continuation state."
            ),
        )
    }
    candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=draw,
        mechanistic_state=mechanism,
        reservoir_state=reservoir,
        seven_d_log10_values=p0_log10,
        seven_d_role="explicit_prior_draw",
        plating_state_scale_mol_m3=float(
            mech_config["mechanistic_state"].get("plating_state_scale_mol_m3", 1e-5)
        ),
        function_overrides=function_overrides,
    )
    return candidate, ordered_physical, mechanism, reservoir


def _candidate_source_kind_for_proposal(role: str) -> str:
    if role == "synthetic_prior_screen":
        return PURE_PRIOR_SOURCE_KIND
    if role == "stoichiometry_only_ocv_bracket":
        return CONDITIONED_BRACKET_SOURCE_KIND
    raise ValueError(f"unregistered 11D candidate proposal role: {role}")


def _fixed_draw_physical_vector(
    parameter_names: Sequence[str],
    physical_parameters_by_name: Mapping[str, float],
    *,
    expected_config_names: Sequence[str] | None = None,
) -> tuple[float, ...]:
    """Map endpoint decoder names with units into the fixed-parameter draw order."""
    from identification_7d.fixed_parameters import _EXPECTED_11D_CONFIG_NAMES

    expected = tuple(
        _EXPECTED_11D_CONFIG_NAMES
        if expected_config_names is None
        else expected_config_names
    )
    if tuple(parameter_names) != expected or set(physical_parameters_by_name) != set(expected):
        raise ValueError("decoded 11D candidate configuration names/order changed")
    values = tuple(float(physical_parameters_by_name[name]) for name in expected)
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError("decoded 11D physical draw contains a nonfinite value")
    return values


def _rpt100_parameter_provenance(candidate: Any) -> dict[str, Any]:
    return {
        "cell_id": CELL_ID,
        "rpt_cycle": RPT_CYCLE,
        "completed_event": "rpt100_effective_full_charge_state",
        "state_kind": "parameter_values_initial_conditions",
        "state_semantics": "rpt100_effective_state_plus_explicit_7d_degradation_initial_conditions",
        "complete_7d_initial_conditions": True,
        "source": "clean_cell8_rpt100_rebuilt_from_explicit_11d_candidate_provenance",
        "candidate_provenance": dict(candidate.rpt100_conditioning_state),
    }


def _initial_boundary_and_handoff(runner, nominal_reservoir: Mapping[str, Any]):
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import (
        WettedDomainHandoff,
        evaluate_wetted_initial_state,
    )
    from cccv_simulation.wetted_domain import SolidLithiumInventory

    # The initial handoff is first staged from the nominal JSON values only to
    # construct a model. The accepted boundary below is rebuilt from the actual
    # DFN native integrals and is never used to hide a residual.
    actual = evaluate_wetted_initial_state(
        runner.model,
        runner.parameter_values,
        runner.solver,
        runner.var_pts,
        fraction=1.0,
        runtime_cache=runner.step_runtime_cache,
        runtime_context_key=runner.runtime_context_key(),
    )
    pore = float(actual["accessible_pore_volume_m3"])
    lithium = float(actual["electrolyte_lithium_mol"])
    solid = SolidLithiumInventory(**actual["solid_lithium_mol"])
    ledger = initial_liquid_inventory_ledger(
        actual_pore_volume_m3=pore,
        actual_liquid_lithium_mol=lithium,
        nominal_reservoir=nominal_reservoir,
    )
    direct_integral = dict(actual["liquid_lithium_integral_audit"])
    nominal_integral_gate = validate_initial_liquid_integral_against_nominal_pore(
        direct_liquid_lithium_mol=float(direct_integral["liquid_lithium_mol"]),
        nominal_wet_pore_volume_m3=float(
            nominal_reservoir["jelly_roll_electrolyte_volume_m3"]
        ),
    )
    direct_integral["nominal_initial_state_gate"] = nominal_integral_gate
    direct_integral["raw_native_pore_minus_nominal_config_pore_m3"] = (
        float(direct_integral["pore_volume_m3"])
        - float(nominal_reservoir["jelly_roll_electrolyte_volume_m3"])
    )
    if not nominal_integral_gate[
        "matches_nominal_1200_mol_m3_times_initial_wet_pore"
    ]:
        raise ValueError(
            "direct native liquid Li integral differs from 1200 mol/m3 times nominal wet pore volume: "
            f"{nominal_integral_gate['raw_initial_state_definition_difference_mol']:.12g} mol"
        )
    ledger["direct_dfn_liquid_lithium_integral"] = direct_integral
    ledger["actual_dfn_initial_pools"] = {
        "solid_lithium_mol": dict(actual["solid_lithium_mol"]),
        "liquid_lithium_mol": lithium,
        "liquid_ec_mol": ledger["actual_dfn_initial_state"]["liquid_ec_mol"],
        "pore_volume_m3": pore,
        "external_reservoir_lithium_mol": float(
            nominal_reservoir["external_reservoir_lithium_mol"]
        ),
        "external_reservoir_ec_mol": float(
            nominal_reservoir["external_reservoir_ec_mol"]
        ),
    }
    local = DryoutBoundary(
        pore_volume_m3=pore,
        jelly_roll_liquid_volume_m3=pore,
        reservoir_volume_m3=float(nominal_reservoir["external_reservoir_volume_m3"]),
        jelly_roll_lithium_mol=lithium,
        jelly_roll_ec_mol=ledger["actual_dfn_initial_state"]["liquid_ec_mol"],
        reservoir_lithium_mol=float(nominal_reservoir["external_reservoir_lithium_mol"]),
        reservoir_ec_mol=float(nominal_reservoir["external_reservoir_ec_mol"]),
        effective_wetted_fraction=1.0,
    )
    boundary = AccessibleDomainBoundary(
        accessible_fraction=1.0,
        dry_pore_volume_m3=0.0,
        local=local,
        dry_solid_increment=_zero_solid_inventory(),
    )
    handoff = WettedDomainHandoff(
        source_fraction=1.0,
        target_fraction=1.0,
        source_liquid_lithium_mol=lithium,
        target_liquid_lithium_mol=lithium,
        target_pore_volume_m3=pore,
        target_solid_lithium=solid,
    )
    runner.handoff = handoff
    return boundary, handoff, 0.0, ledger


def _make_rpt_runner(
    *,
    candidate,
    log10_7d_parameters,
    solver_config,
    domain_config,
    handoff,
    thermal_config=None,
    output_period_s=None,
    flux_diagnostic_accumulators=False,
    step_runtime_cache=None,
):
    from cccv_simulation.wetted_domain_forward import (
        JouleMj1WettedDomainForward,
        build_registered_idaklu_solver,
    )

    runner = JouleMj1WettedDomainForward(
        full_parameter_values=candidate.parameter_values,
        log10_7d_parameters=log10_7d_parameters,
        solver=build_registered_idaklu_solver(
            rtol=float(solver_config["rtol"]),
            atol=float(solver_config["atol"]),
            root_tol=float(solver_config["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_config["registered_algebraic_root_step_tol"]),
        ),
        handoff=handoff,
        amount_tolerance_mol=float(domain_config["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_config["volume_tolerance_m3"]),
        max_step_duration=solver_config["max_step_duration"],
        var_pts=solver_config["var_pts"],
        positive_current_candidate=True,
        material_volume_porosity_candidate=True,
        negative_jtot_atol_a_m2=float(solver_config["negative_jtot_atol_a_m2"]),
        negative_jtot_atol_allow_cv=True,
        output_period_s=output_period_s,
        flux_diagnostic_accumulators=flux_diagnostic_accumulators,
        step_runtime_cache=step_runtime_cache,
        **({"thermal_config": thermal_config} if thermal_config is not None else {}),
    )
    if thermal_config is not None:
        model_options = dict(runner.model.options)
        if any(
            model_options.get(name) != value
            for name, value in _LUMPED_THERMAL_MODEL_OPTIONS.items()
        ):
            raise ValueError("Issue #38 thermal runner omitted one of the two lumped options")
    return runner


def _rebuild_rpt_runner_for_handoff(
    runner,
    *,
    candidate,
    solver_config,
    domain_config,
    handoff,
    thermal_config,
):
    """Build a batch runner with inputs bound to this handoff and reuse its cache."""
    return _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=runner._runtime_log10_7d_parameters,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=handoff,
        thermal_config=thermal_config,
        output_period_s=getattr(runner, "output_period_s", None),
        flux_diagnostic_accumulators=bool(
            getattr(runner, "flux_diagnostic_accumulators_enabled", False)
        ),
        step_runtime_cache=getattr(runner, "step_runtime_cache", None),
    )


def _run_anchor_discharge(
    *,
    runner,
    candidate,
    reference,
    boundary,
    handoff,
    mechanical_lam_increment_mol,
    ec_partial_molar_volume_m3_mol,
):
    from cccv_simulation.rpt_protocol import (
        _negative_jtot_atol_audit_matches_batch,
        nominal_rpt_batch_plan,
    )

    plan = nominal_rpt_batch_plan(
        RPT_CYCLE, reference, anchor_at_0p1c_discharge=True
    )
    batch = plan["batches"][0]
    result = runner.run_coupled_rpt100_anchor(
        batch=batch,
        starting_solution=None,
        starting_state_provenance=_rpt100_parameter_provenance(candidate),
        boundary=boundary,
        mechanical_lam_increment_mol=mechanical_lam_increment_mol,
        ec_partial_molar_volume_m3_mol=float(ec_partial_molar_volume_m3_mol),
    )
    if result.get("status") == "completed" and runner.negative_jtot_atol_a_m2 is not None:
        if not _negative_jtot_atol_audit_matches_batch(
            result["forward"].get("negative_jtot_atol_audit"),
            batch,
            runner.negative_jtot_atol_a_m2,
        ):
            raise ValueError("RPT100 M1 replay did not pass named jtot tolerance verification")
    return plan, result


def _raw_qv_score(result, observed_qv: np.ndarray) -> tuple[float, float, float]:
    if result.get("status") != "completed":
        raise RuntimeError(f"candidate RPT100 0.1C discharge did not complete: {result.get('status')}")
    step_results = result["forward"]["step_results"]
    return _interpolate_model_qv(step_results, observed_qv)


def _discharge_capacity_components(step_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    cc = 0.0
    cv = 0.0
    for step in step_results:
        if not isinstance(step, Mapping):
            raise ValueError("capacity decomposition requires named step evidence")
        phase = str(step.get("phase", "")).lower()
        if phase == "discharge_cc":
            cc += float(step["discharge_capacity_change_ah"])
        elif phase == "discharge_cv":
            cv += float(step["discharge_capacity_change_ah"])
    if not all(math.isfinite(value) for value in (cc, cv)) or cc < 0 or cv < 0:
        raise ValueError("discharge CC/CV capacity components are nonphysical")
    return {"q_cc_ah": cc, "q_cv_ah": cv, "q_total_ah": cc + cv}


def _placeholder_handoff(nominal_reservoir: Mapping[str, Any]):
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    volume = float(nominal_reservoir["jelly_roll_electrolyte_volume_m3"])
    lithium = float(nominal_reservoir["jelly_roll_lithium_mol"])
    return WettedDomainHandoff(
        source_fraction=1.0,
        target_fraction=1.0,
        source_liquid_lithium_mol=lithium,
        target_liquid_lithium_mol=lithium,
        target_pore_volume_m3=volume,
        target_solid_lithium=_zero_solid_inventory(),
    )


def _handoff_after_coupled_result(result: Mapping[str, Any]):
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff

    transition = result.get("boundary_update")
    accepted = (
        transition.get("accepted") is True
        if isinstance(transition, Mapping)
        else getattr(transition, "accepted", False)
    )
    if transition is None or not accepted:
        raise ValueError("coupled result has no accepted boundary update")
    if isinstance(transition, Mapping) or hasattr(transition, "__dataclass_fields__"):
        record = dict(result)
        record["boundary_update"] = (
            dict(transition)
            if isinstance(transition, Mapping)
            else asdict(transition)
        )
        boundary, handoff = rebuild_boundary_and_handoff(record)
    else:
        # Lightweight test doubles still exercise the same source/target rule.
        boundary = transition.state
        handoff = WettedDomainHandoff(
            source_fraction=float(transition.diagnostics.old_accessible_fraction),
            target_fraction=boundary.accessible_fraction,
            source_liquid_lithium_mol=float(
                transition.source_dfn_end_liquid_lithium_mol
            ),
            target_liquid_lithium_mol=float(
                transition.target_mixed_liquid_lithium_mol
            ),
            target_pore_volume_m3=boundary.local.pore_volume_m3,
            target_solid_lithium=transition.solid_transfer.wetted,
        )
    dryout_observables = result.get("dryout_observables")
    endpoint_values = (
        dryout_observables.get("endpoint_values")
        if isinstance(dryout_observables, Mapping)
        else None
    )
    if isinstance(endpoint_values, Mapping):
        from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S

        try:
            pore_by_fraction = (
                L_N * float(np.asarray(endpoint_values["negative_porosity"]).reshape(-1)[-1])
                + L_S * float(np.asarray(endpoint_values["separator_porosity"]).reshape(-1)[-1])
                + L_P * float(np.asarray(endpoint_values["positive_porosity"]).reshape(-1)[-1])
            )
            target_pore_volume_m3 = float(handoff.target_pore_volume_m3)
            current_fraction = float(handoff.target_fraction)
            source_fraction = float(handoff.source_fraction)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            pore_by_fraction = math.nan
            target_pore_volume_m3 = math.nan
            current_fraction = math.nan
            source_fraction = math.nan
        if (
            math.isfinite(pore_by_fraction)
            and pore_by_fraction > 0.0
            and math.isfinite(target_pore_volume_m3)
            and target_pore_volume_m3 > 0.0
            and math.isfinite(current_fraction)
            and math.isfinite(source_fraction)
        ):
            def model_pore_volume(fraction: float) -> float:
                # Match evaluate_wetted_initial_state's multiplication order exactly.
                return float(fraction * AREA * pore_by_fraction)

            fraction_candidates = {current_fraction}
            ideal_fraction = target_pore_volume_m3 / (AREA * pore_by_fraction)
            for seed in (ideal_fraction, current_fraction):
                lower = upper = float(seed)
                for _ in range(9):
                    fraction_candidates.update((lower, upper))
                    lower = math.nextafter(lower, 0.0)
                    upper = math.nextafter(upper, math.inf)
            exact_fractions = [
                fraction
                for fraction in fraction_candidates
                if (
                    math.isfinite(fraction)
                    and 0.0 < fraction <= source_fraction
                    and model_pore_volume(fraction) == target_pore_volume_m3
                )
            ]
            if exact_fractions:
                corrected_fraction = min(
                    exact_fractions,
                    key=lambda fraction: (
                        abs(fraction - current_fraction),
                        abs(fraction - ideal_fraction),
                    ),
                )
                if corrected_fraction != current_fraction:
                    boundary = replace(boundary, accessible_fraction=corrected_fraction)
                    handoff = replace(handoff, target_fraction=corrected_fraction)
                    if isinstance(result, dict):
                        result["accessible_fraction_exact_pore_mapping"] = {
                            "applied": True,
                            "original_fraction": current_fraction,
                            "mapped_fraction": corrected_fraction,
                            "fraction_delta": corrected_fraction - current_fraction,
                            "target_pore_volume_m3": target_pore_volume_m3,
                            "reconstructed_pore_before_m3": model_pore_volume(current_fraction),
                            "reconstructed_pore_after_m3": model_pore_volume(corrected_fraction),
                            "method": "nearest_float_fraction_with_exact_registered_pore_equality",
                            "tolerance_changed": False,
                        }
            else:
                valid_fractions = [
                    fraction
                    for fraction in fraction_candidates
                    if math.isfinite(fraction) and 0.0 < fraction <= source_fraction
                ]
                if valid_fractions:
                    closest_fraction = min(
                        valid_fractions,
                        key=lambda fraction: (
                            abs(model_pore_volume(fraction) - target_pore_volume_m3),
                            abs(fraction - current_fraction),
                        ),
                    )
                    representable_pore_volume_m3 = model_pore_volume(closest_fraction)
                    pore_roundoff = representable_pore_volume_m3 - target_pore_volume_m3
                    if abs(pore_roundoff) <= math.ulp(target_pore_volume_m3):
                        original_dry_pore_volume_m3 = float(boundary.dry_pore_volume_m3)
                        original_physical_pore_volume_m3 = (
                            original_dry_pore_volume_m3 + target_pore_volume_m3
                        )
                        dry_candidate = (
                            original_physical_pore_volume_m3
                            - representable_pore_volume_m3
                        )
                        dry_candidates = {dry_candidate}
                        lower = upper = dry_candidate
                        for _ in range(9):
                            lower = math.nextafter(lower, 0.0)
                            upper = math.nextafter(upper, math.inf)
                            dry_candidates.update((lower, upper))
                        exact_dry_volumes = [
                            value
                            for value in dry_candidates
                            if (
                                math.isfinite(value)
                                and value >= 0.0
                                and value + representable_pore_volume_m3
                                == original_physical_pore_volume_m3
                            )
                        ]
                        if exact_dry_volumes:
                            corrected_dry_pore_volume_m3 = min(
                                exact_dry_volumes,
                                key=lambda value: abs(value - dry_candidate),
                            )
                            corrected_local = replace(
                                boundary.local,
                                pore_volume_m3=representable_pore_volume_m3,
                                jelly_roll_liquid_volume_m3=representable_pore_volume_m3,
                            )
                            boundary = replace(
                                boundary,
                                accessible_fraction=closest_fraction,
                                dry_pore_volume_m3=corrected_dry_pore_volume_m3,
                                local=corrected_local,
                            )
                            handoff = replace(
                                handoff,
                                target_fraction=closest_fraction,
                                target_pore_volume_m3=representable_pore_volume_m3,
                            )
                            if isinstance(result, dict):
                                result["accessible_fraction_exact_pore_mapping"] = {
                                    "applied": True,
                                    "original_fraction": current_fraction,
                                    "mapped_fraction": closest_fraction,
                                    "fraction_delta": closest_fraction - current_fraction,
                                    "external_target_pore_volume_m3": target_pore_volume_m3,
                                    "model_representable_pore_volume_m3": representable_pore_volume_m3,
                                    "wet_pore_volume_delta_m3": pore_roundoff,
                                    "original_dry_pore_volume_m3": original_dry_pore_volume_m3,
                                    "mapped_dry_pore_volume_m3": corrected_dry_pore_volume_m3,
                                    "physical_total_pore_volume_before_m3": original_physical_pore_volume_m3,
                                    "physical_total_pore_volume_after_m3": (
                                        corrected_dry_pore_volume_m3
                                        + representable_pore_volume_m3
                                    ),
                                    "method": "one_ulp_wet_dry_pore_repartition_for_exact_native_volume",
                                    "tolerance_changed": False,
                                }
    forward = result["forward"]
    return (
        boundary,
        handoff,
        float(result["mechanical_lam_increment_mol"]),
        forward["continuation_solution"].last_state,
        dict(forward["continuation_state_provenance"]),
    )


def _batch_initial_conservation(
    result: Mapping[str, Any],
    incoming_handoff,
) -> dict[str, Any]:
    forward = result.get("forward")
    if not isinstance(forward, Mapping):
        raise ValueError("coupled result is missing its forward diagnostics")
    audit = forward.get("initial_state_audit")
    if not isinstance(audit, Mapping):
        raise ValueError("coupled result is missing its initial-state audit")
    solid_expected = asdict(incoming_handoff.target_solid_lithium)
    solid_actual = audit["solid_lithium_mol"]
    per_pool = {
        name: float(solid_actual[name]) - float(solid_expected[name])
        for name in solid_expected
    }
    liquid = float(audit["electrolyte_lithium_mol"]) - float(
        incoming_handoff.target_liquid_lithium_mol
    )
    total = float(result["whole_cell_lithium_balance_residual_mol"])
    pore = float(audit["accessible_pore_volume_m3"]) - float(
        incoming_handoff.target_pore_volume_m3
    )
    return {
        "per_pool_solid_lithium_residuals_mol": per_pool,
        "liquid_lithium_residual_mol": liquid,
        "whole_cell_lithium_residual_mol": total,
        "raw_pore_volume_residual_m3": pore,
        "max_abs_li_residual_mol": max(
            [abs(total), abs(liquid), *(abs(value) for value in per_pool.values())]
        ),
    }


def _hard_conservation_gate(
    initial_state: Mapping[str, Any],
    coupled: Mapping[str, Any],
    flux_closure: Mapping[str, Any],
    *,
    require_flux_closure: bool = True,
) -> dict[str, Any]:
    """Fail closed on raw initial, independent total, per-pool, and pore balances."""
    reasons: list[str] = []
    initial_residuals = [
        *map(float, initial_state.get("per_pool_solid_lithium_residuals_mol", {}).values()),
        float(initial_state.get("liquid_lithium_residual_mol", math.nan)),
        float(initial_state.get("whole_cell_lithium_residual_mol", math.nan)),
    ]
    if not np.isfinite(np.asarray(initial_residuals, dtype=np.float64)).all():
        reasons.append("initial_state_inventory_residual_missing_or_nonfinite")
    elif any(abs(value) >= LI_CLOSURE_LIMIT_MOL for value in initial_residuals):
        reasons.append("initial_state_inventory_closure_ge_1e-12_mol")

    whole_cell = float(coupled.get("whole_cell_lithium_balance_residual_mol", math.nan))
    independent_total = float(
        flux_closure.get("independent_whole_cell_total_lithium_residual_mol", math.nan)
    )
    if not math.isfinite(whole_cell) or abs(whole_cell) >= LI_CLOSURE_LIMIT_MOL:
        reasons.append("forward_whole_cell_lithium_residual_ge_1e-12_mol")
    if not math.isfinite(independent_total) or abs(independent_total) >= LI_CLOSURE_LIMIT_MOL:
        reasons.append("independent_whole_cell_lithium_residual_ge_1e-12_mol")

    strict_flux = np.asarray(
        flux_closure.get("all_strict_lithium_residuals_mol", []), dtype=np.float64
    )
    if require_flux_closure:
        if strict_flux.size == 0 or not np.isfinite(strict_flux).all():
            reasons.append("per_pool_flux_or_handoff_residual_missing_or_nonfinite")
        elif np.any(np.abs(strict_flux) >= LI_CLOSURE_LIMIT_MOL):
            reasons.append("per_pool_flux_or_handoff_residual_ge_1e-12_mol")

    pore = float(initial_state.get("raw_pore_volume_residual_m3", math.nan))
    if not math.isfinite(pore) or pore != RAW_PORE_VOLUME_LIMIT_M3:
        reasons.append("raw_pore_volume_residual_not_exact_zero")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "strict_lithium_limit_mol": LI_CLOSURE_LIMIT_MOL,
        "raw_pore_volume_required_m3": RAW_PORE_VOLUME_LIMIT_M3,
        "initial_state_lithium_residuals_mol": initial_residuals,
        "forward_whole_cell_lithium_residual_mol": whole_cell,
        "independent_whole_cell_lithium_residual_mol": independent_total,
        "per_pool_and_handoff_flux_residuals_mol": strict_flux.tolist(),
        "per_pool_flux_closure_required": bool(require_flux_closure),
        "per_pool_flux_closure_is_diagnostic": not bool(require_flux_closure),
        "raw_pore_volume_residual_m3": pore,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
def _solution_endpoint_value(solution, variable_name: str, endpoint: int) -> float:
    try:
        values = np.asarray(solution[variable_name].entries, dtype=np.float64).reshape(-1)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"conservation closure is missing native variable {variable_name!r}") from exc
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"conservation variable {variable_name!r} is empty or nonfinite")
    return float(values[0] if endpoint == 0 else values[-1])


def _integrate_signed_reaction_amount(
    solution,
    *,
    variable_name: str,
    accessible_fraction: float,
    electrode_thickness_m: float,
) -> float:
    """Integrate signed a*j/F using the discrete wet DFN electrode volume."""
    from configs.cell_specs.lg_mj1_spec import AREA

    cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
    steps = list(getattr(cycle, "steps", None) or [])
    if not steps:
        raise ValueError("flux integration requires step-resolved native DFN output")
    amount = 0.0
    wet_volume_m3 = float(accessible_fraction) * float(AREA) * float(electrode_thickness_m)
    for step in steps:
        times = np.asarray(step.t, dtype=np.float64).reshape(-1)
        current = _solution_series(step, variable_name, expected_time_count=times.size)
        if times.size < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("flux integration step must have increasing times")
        amount += float(
            np.trapezoid(current, times) * wet_volume_m3 / FARADAY_C_MOL
        )
    return amount


def _integrate_plating_directional_amounts(
    solution, *, accessible_fraction: float
) -> tuple[float, float]:
    from configs.cell_specs.lg_mj1_spec import AREA, L_N

    cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
    steps = list(getattr(cycle, "steps", None) or [])
    deposition_mol = 0.0
    stripping_mol = 0.0
    wet_volume_m3 = float(accessible_fraction) * float(AREA) * float(L_N)
    for step in steps:
        times = np.asarray(step.t, dtype=np.float64).reshape(-1)
        current = _solution_series(step, PLATING_JV_VARIABLE, expected_time_count=times.size)
        if times.size < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("plating integration step must have increasing times")
        scale = wet_volume_m3 / FARADAY_C_MOL
        deposition_mol += float(np.trapezoid(np.maximum(-current, 0.0), times) * scale)
        stripping_mol += float(np.trapezoid(np.maximum(current, 0.0), times) * scale)
    return deposition_mol, stripping_mol


def _integrate_dead_lithium_conversion(
    solution,
    *,
    accessible_fraction: float,
    gamma0_s: float,
    sei_reference_thickness_m: float,
) -> float:
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from cccv_simulation.dryout_observables import _normalized_axial_weights

    cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
    steps = list(getattr(cycle, "steps", None) or [])
    if not steps:
        raise ValueError("dead-lithium conversion integration requires step-resolved output")
    model = solution.all_models[-1]
    mesh = getattr(model, "mesh", None)
    mesh_domain = mesh["negative electrode"] if mesh is not None else None
    amount = 0.0
    for step in steps:
        times = np.asarray(step.t, dtype=np.float64).reshape(-1)
        sei_var = step["Negative SEI thickness [m]"]
        plated_var = step["Negative lithium plating concentration [mol.m-3]"]
        sei = np.asarray(sei_var.entries, dtype=np.float64)
        plated = np.asarray(plated_var.entries, dtype=np.float64)
        if sei.ndim == 1:
            sei = sei.reshape(-1, times.size)
        if plated.ndim == 1:
            plated = plated.reshape(-1, times.size)
        if (
            sei.ndim != 2
            or plated.shape != sei.shape
            or sei.shape[1] != times.size
            or not np.isfinite(sei).all()
            or not np.isfinite(plated).all()
            or np.any(sei <= 0)
        ):
            raise ValueError("dead-lithium local SEI/plated profiles are invalid")
        weights = _normalized_axial_weights(
            sei.shape[0], sei_var, plated_var, mesh_domain,
            submesh_name="negative electrode", model=model,
        )
        rate = (
            float(accessible_fraction) * float(AREA) * float(L_N)
            * (weights @ ((float(gamma0_s) * float(sei_reference_thickness_m) / sei) * plated))
        )
        if times.size < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("dead-lithium integration step must have increasing times")
        amount += float(np.trapezoid(rate, times))
    return amount


def expected_lithium_pool_deltas_from_fluxes(
    *,
    j_n_signed_mol: float,
    j_p_signed_mol: float,
    j_sei_signed_mol: float,
    j_crack_signed_mol: float,
    deposition_mol: float,
    stripping_mol: float,
    dead_conversion_mol: float,
    lam_negative_mol: float,
    lam_positive_mol: float,
) -> dict[str, float]:
    """Apply the frozen signed-flux lithium balance for each native pool."""
    values = (
        j_n_signed_mol,
        j_p_signed_mol,
        j_sei_signed_mol,
        j_crack_signed_mol,
        deposition_mol,
        stripping_mol,
        dead_conversion_mol,
        lam_negative_mol,
        lam_positive_mol,
    )
    if not np.isfinite(np.asarray(values, dtype=np.float64)).all():
        raise ValueError("lithium flux amounts must be finite")
    return {
        "negative_particles_mol": -j_n_signed_mol - lam_negative_mol,
        "positive_particles_mol": -j_p_signed_mol - lam_positive_mol,
        "planar_sei_mol": -j_sei_signed_mol,
        "crack_sei_mol": -j_crack_signed_mol,
        "plated_mol": deposition_mol - stripping_mol - dead_conversion_mol,
        "dead_mol": dead_conversion_mol,
        "electrolyte_mol": (
            j_n_signed_mol + j_p_signed_mol + j_sei_signed_mol
            + j_crack_signed_mol + stripping_mol - deposition_mol
        ),
        "lam_negative_mol": lam_negative_mol,
        "lam_positive_mol": lam_positive_mol,
    }


def _accepted_boundary_transition_parts(
    transition: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read the same accepted handoff from either native dataclasses or RPT JSON records."""
    from dataclasses import asdict as dataclass_asdict

    if isinstance(transition, Mapping):
        if transition.get("accepted") is not True:
            raise ValueError("flux closure requires the accepted wet/dry/reservoir handoff")
        transfer = transition.get("solid_transfer")
        state = transition.get("state")
        if not isinstance(transfer, Mapping) or not isinstance(state, Mapping):
            raise ValueError("accepted boundary transition record is incomplete")
        transfer_wet = transfer.get("wetted")
        transfer_dry = state.get("dry_solid_increment")
        end_local = state.get("local")
        if not all(isinstance(value, Mapping) for value in (transfer_wet, transfer_dry, end_local)):
            raise ValueError("accepted boundary transition record lacks lithium-pool mappings")
        return dict(transfer_wet), dict(transfer_dry), dict(end_local)

    if not getattr(transition, "accepted", False):
        raise ValueError("flux closure requires the accepted wet/dry/reservoir handoff")
    transfer = getattr(transition, "solid_transfer", None)
    state = getattr(transition, "state", None)
    if transfer is None or state is None:
        raise ValueError("accepted boundary transition is incomplete")
    return (
        dataclass_asdict(transfer.wetted),
        dataclass_asdict(state.dry_solid_increment),
        dataclass_asdict(state.local),
    )


def flux_consistent_lithium_closure(
    coupled: Mapping[str, Any],
    *,
    incoming_handoff,
    incoming_boundary,
    mechanical_lam_before_mol: float,
    parameter_values: Any,
    accessible_fraction: float,
) -> dict[str, Any]:
    """Check native Li pools against signed DFN reaction and handoff fluxes."""
    from dataclasses import asdict as dataclass_asdict
    from cccv_simulation.wetted_domain_forward import extract_wetted_solid_lithium
    from configs.cell_specs.lg_mj1_spec import L_N, L_P

    forward = coupled.get("forward")
    if (
        not isinstance(forward, Mapping)
        or forward.get("continuation_solution") is None
    ):
        raise ValueError("flux closure requires a completed native forward trajectory")
    solution = forward["continuation_solution"]
    initial_audit = forward.get("initial_state_audit")
    if not isinstance(initial_audit, Mapping):
        raise ValueError("flux closure requires the native mapped initial-state audit")
    start_solid = {name: float(value) for name, value in initial_audit["solid_lithium_mol"].items()}
    initial_mapping_residuals = {
        f"initial_{name}_handoff_mapping_mol": float(value)
        - float(getattr(incoming_handoff.target_solid_lithium, name))
        for name, value in start_solid.items()
    }
    end_solid = dataclass_asdict(extract_wetted_solid_lithium(
        solution,
        lithium_per_sei_mole=float(parameter_values["Ratio of lithium moles to SEI moles"]),
    ))
    start_liquid = float(initial_audit["electrolyte_lithium_mol"])
    start_liquid_boundary = float(incoming_handoff.target_liquid_lithium_mol)
    initial_mapping_residuals["initial_liquid_handoff_mapping_mol"] = (
        start_liquid - start_liquid_boundary
    )
    end_liquid = _solution_endpoint_value(solution, "Total lithium in electrolyte [mol]", -1)
    dryout = coupled.get("dryout_observables")
    if not isinstance(dryout, Mapping):
        raise ValueError("flux closure requires endpoint dryout observables")
    loss_increments = dryout.get("loss_increments_mol")
    if not isinstance(loss_increments, Mapping):
        raise ValueError("flux closure requires registered LAM loss increments")
    lam_n = float(loss_increments["negative_lam_lithium_loss_mol"])
    lam_p = float(loss_increments["positive_lam_lithium_loss_mol"])
    gamma0 = float(parameter_values["Dead lithium decay constant [s-1]"])
    sei_reference = float(parameter_values["Initial SEI thickness [m]"])
    j_n = _integrate_signed_reaction_amount(
        solution,
        variable_name="X-averaged negative electrode volumetric interfacial current density [A.m-3]",
        accessible_fraction=accessible_fraction,
        electrode_thickness_m=L_N,
    )
    j_p = _integrate_signed_reaction_amount(
        solution,
        variable_name="X-averaged positive electrode volumetric interfacial current density [A.m-3]",
        accessible_fraction=accessible_fraction,
        electrode_thickness_m=L_P,
    )
    j_sei = _integrate_signed_reaction_amount(
        solution,
        variable_name="X-averaged negative electrode SEI volumetric interfacial current density [A.m-3]",
        accessible_fraction=accessible_fraction,
        electrode_thickness_m=L_N,
    )
    j_crack = _integrate_signed_reaction_amount(
        solution,
        variable_name="X-averaged negative electrode SEI on cracks volumetric interfacial current density [A.m-3]",
        accessible_fraction=accessible_fraction,
        electrode_thickness_m=L_N,
    )
    deposition, stripping = _integrate_plating_directional_amounts(
        solution, accessible_fraction=accessible_fraction
    )
    dead_conversion = _integrate_dead_lithium_conversion(
        solution,
        accessible_fraction=accessible_fraction,
        gamma0_s=gamma0,
        sei_reference_thickness_m=sei_reference,
    )
    expected_delta = expected_lithium_pool_deltas_from_fluxes(
        j_n_signed_mol=j_n,
        j_p_signed_mol=j_p,
        j_sei_signed_mol=j_sei,
        j_crack_signed_mol=j_crack,
        deposition_mol=deposition,
        stripping_mol=stripping,
        dead_conversion_mol=dead_conversion,
        lam_negative_mol=lam_n,
        lam_positive_mol=lam_p,
    )
    actual_delta = {
        name: float(end_solid[name]) - float(start_solid[name])
        for name in end_solid
    }
    actual_delta["electrolyte_mol"] = end_liquid - start_liquid
    actual_delta["lam_negative_mol"] = lam_n
    actual_delta["lam_positive_mol"] = lam_p
    pool_residuals = {
        name: actual_delta[name] - expected_delta[name]
        for name in expected_delta
    }
    transition = coupled.get("boundary_update")
    if transition is None:
        raise ValueError("flux closure requires the accepted wet/dry/reservoir handoff")
    transfer_wet, transfer_dry, end_local = _accepted_boundary_transition_parts(transition)
    incoming_dry = dataclass_asdict(incoming_boundary.dry_solid_increment)
    handoff_residuals = {
        f"solid_{name}_wet_dry_transfer_mol": (
            float(transfer_wet[name]) + float(transfer_dry[name])
            - float(end_solid[name]) - float(incoming_dry[name])
        )
        for name in transfer_wet
    }
    handoff_residuals["liquid_reservoir_transfer_mol"] = (
        float(end_local["jelly_roll_lithium_mol"])
        + float(end_local["reservoir_lithium_mol"])
        - end_liquid
        - float(incoming_boundary.local.reservoir_lithium_mol)
    )
    whole_cell_residual = (
        sum(float(value) for value in transfer_wet.values())
        + sum(float(value) for value in transfer_dry.values())
        + float(end_local["jelly_roll_lithium_mol"])
        + float(end_local["reservoir_lithium_mol"])
        + float(coupled["mechanical_lam_increment_mol"])
        - sum(start_solid.values())
        - sum(incoming_dry.values())
        - start_liquid_boundary
        - float(incoming_boundary.local.reservoir_lithium_mol)
        - float(mechanical_lam_before_mol)
    )
    all_residuals = [
        *pool_residuals.values(),
        *initial_mapping_residuals.values(),
        *handoff_residuals.values(),
        whole_cell_residual,
        float(coupled["whole_cell_lithium_balance_residual_mol"]),
    ]
    return {
        "reaction_amounts_mol": {
            "J_n_signed": j_n,
            "J_p_signed": j_p,
            "J_SEI_signed": j_sei,
            "J_crack_signed_actual_crack_area": j_crack,
            "deposition_D_positive": deposition,
            "stripping_S_positive": stripping,
            "dead_conversion_G": dead_conversion,
            "LAM_negative_L_n": lam_n,
            "LAM_positive_L_p": lam_p,
        },
        "actual_pool_deltas_mol": actual_delta,
        "expected_pool_deltas_from_signed_fluxes_mol": expected_delta,
        "per_pool_flux_residuals_mol": pool_residuals,
        "initial_state_handoff_mapping_residuals_mol": initial_mapping_residuals,
        "handoff_equal_and_opposite_residuals_mol": handoff_residuals,
        "independent_whole_cell_total_lithium_residual_mol": whole_cell_residual,
        "forward_whole_cell_lithium_residual_mol": float(
            coupled["whole_cell_lithium_balance_residual_mol"]
        ),
        "all_strict_lithium_residuals_mol": [float(value) for value in all_residuals],
        "per_pool_flux_closure_passed": bool(
            max(abs(value) for value in pool_residuals.values()) < LI_CLOSURE_LIMIT_MOL
        ),
        "handoff_equal_opposite_passed": bool(
            max(abs(value) for value in handoff_residuals.values()) < LI_CLOSURE_LIMIT_MOL
        ),
        "independent_whole_cell_total_passed": bool(
            abs(whole_cell_residual) < LI_CLOSURE_LIMIT_MOL
        ),
    }


def _issue38_short_trajectory_flux_audit(
    *,
    solution,
    initial_state_audit: Mapping[str, Any],
    parameter_values: Any,
) -> dict[str, Any]:
    """Compare independent inventory changes with posthoc and model ODE flux integrals."""
    from dataclasses import asdict as dataclass_asdict
    from cccv_simulation.dryout_observables import extract_joule_mj1_dryout_observables
    from cccv_simulation.wetted_domain_forward import (
        extract_wetted_solid_lithium,
        _ISSUE38_FLUX_DIAGNOSTIC_POOLS,
    )
    from configs.cell_specs.lg_mj1_spec import L_N, L_P

    model = solution.all_models[-1]
    accumulator_audit = getattr(model, "_issue38_flux_diagnostic_accumulators", None)
    if not isinstance(accumulator_audit, Mapping) or accumulator_audit.get("enabled") is not True:
        model_variables = getattr(model, "variables", {})
        net_names = {
            pool: f"Issue38 diagnostic cumulative net Li transfer to {pool} [mol]"
            for pool in _ISSUE38_FLUX_DIAGNOSTIC_POOLS
        }
        exchange_names = {
            pool: f"Issue38 diagnostic cumulative absolute Li exchange for {pool} [mol]"
            for pool in _ISSUE38_FLUX_DIAGNOSTIC_POOLS
        }
        if all(name in model_variables for name in (*net_names.values(), *exchange_names.values())):
            accumulator_audit = {
                "enabled": True,
                "net_integral_variables": net_names,
                "absolute_exchange_variables": exchange_names,
                "method": "model_rhs_integrates signed physical flux combinations and separate absolute exchange rates",
            }
    if not isinstance(accumulator_audit, Mapping) or accumulator_audit.get("enabled") is not True:
        raise ValueError("short trajectory lacks the opt-in model flux accumulators")
    start_solid = {
        name: float(value)
        for name, value in initial_state_audit["solid_lithium_mol"].items()
    }
    end_solid = dataclass_asdict(extract_wetted_solid_lithium(
        solution,
        lithium_per_sei_mole=float(
            parameter_values["Ratio of lithium moles to SEI moles"]
        ),
    ))
    start_liquid = float(initial_state_audit["electrolyte_lithium_mol"])
    end_liquid = _solution_endpoint_value(
        solution, "Total lithium in electrolyte [mol]", -1
    )
    dryout = extract_joule_mj1_dryout_observables(solution)
    loss_increments = dryout["loss_increments_mol"]
    actual_deltas = {
        name: float(end_solid[name]) - float(start_solid[name])
        for name in start_solid
    }
    actual_deltas["electrolyte_mol"] = end_liquid - start_liquid
    actual_deltas["lam_negative_mol"] = float(
        loss_increments["negative_lam_lithium_loss_mol"]
    )
    actual_deltas["lam_positive_mol"] = float(
        loss_increments["positive_lam_lithium_loss_mol"]
    )
    fraction_values = np.asarray(
        solution["Joule MJ1 accessible electrode domain fraction"].entries,
        dtype=np.float64,
    ).reshape(-1)
    if not fraction_values.size or not np.isfinite(fraction_values).all():
        raise ValueError("short trajectory has no accessible-domain fraction")
    fraction = float(fraction_values[0])
    gamma0 = float(parameter_values["Dead lithium decay constant [s-1]"])
    sei_reference = float(parameter_values["Initial SEI thickness [m]"])
    posthoc_fluxes = {
        "j_n_signed_mol": _integrate_signed_reaction_amount(
            solution,
            variable_name="X-averaged negative electrode volumetric interfacial current density [A.m-3]",
            accessible_fraction=fraction,
            electrode_thickness_m=L_N,
        ),
        "j_p_signed_mol": _integrate_signed_reaction_amount(
            solution,
            variable_name="X-averaged positive electrode volumetric interfacial current density [A.m-3]",
            accessible_fraction=fraction,
            electrode_thickness_m=L_P,
        ),
        "j_sei_signed_mol": _integrate_signed_reaction_amount(
            solution,
            variable_name="X-averaged negative electrode SEI volumetric interfacial current density [A.m-3]",
            accessible_fraction=fraction,
            electrode_thickness_m=L_N,
        ),
        "j_crack_signed_mol": _integrate_signed_reaction_amount(
            solution,
            variable_name="X-averaged negative electrode SEI on cracks volumetric interfacial current density [A.m-3]",
            accessible_fraction=fraction,
            electrode_thickness_m=L_N,
        ),
    }
    posthoc_fluxes["deposition_mol"], posthoc_fluxes["stripping_mol"] = (
        _integrate_plating_directional_amounts(
            solution, accessible_fraction=fraction
        )
    )
    posthoc_fluxes["dead_conversion_mol"] = _integrate_dead_lithium_conversion(
        solution,
        accessible_fraction=fraction,
        gamma0_s=gamma0,
        sei_reference_thickness_m=sei_reference,
    )
    posthoc_fluxes["lam_negative_mol"] = actual_deltas["lam_negative_mol"]
    posthoc_fluxes["lam_positive_mol"] = actual_deltas["lam_positive_mol"]
    posthoc_expected = expected_lithium_pool_deltas_from_fluxes(**posthoc_fluxes)

    net_names = accumulator_audit["net_integral_variables"]
    exchange_names = accumulator_audit["absolute_exchange_variables"]
    model_expected = {
        pool: _solution_endpoint_value(solution, name, -1)
        - _solution_endpoint_value(solution, name, 0)
        for pool, name in net_names.items()
    }
    exchange_amounts = {
        pool: _solution_endpoint_value(solution, name, -1)
        - _solution_endpoint_value(solution, name, 0)
        for pool, name in exchange_names.items()
    }
    benchmark_mol = BENCHMARK_REVERSIBLE_PLATED_LI_MOL[0]
    pools = {}
    for pool in actual_deltas:
        exchange = float(exchange_amounts[pool])
        if not math.isfinite(exchange) or exchange < 0:
            raise ValueError(f"model absolute exchange integral is invalid for {pool}")
        posthoc_residual = float(actual_deltas[pool]) - float(posthoc_expected[pool])
        model_residual = float(actual_deltas[pool]) - float(model_expected[pool])
        near_zero = exchange <= 1e-6
        absolute_limit = 1e-9 if near_zero else None
        relative_error = abs(model_residual) / exchange if exchange > 0 else None
        passed = (
            abs(model_residual) < absolute_limit
            if near_zero
            else relative_error is not None and relative_error < 1e-6
        )
        pools[pool] = {
            "actual_inventory_delta_mol": float(actual_deltas[pool]),
            "posthoc_quadrature_expected_delta_mol": float(posthoc_expected[pool]),
            "posthoc_quadrature_residual_mol": posthoc_residual,
            "model_ode_expected_delta_mol": float(model_expected[pool]),
            "model_ode_flux_residual_mol": model_residual,
            "model_ode_flux_residual_abs_below_1e_12_mol": bool(
                abs(model_residual) < LI_CLOSURE_LIMIT_MOL
            ),
            "model_ode_flux_residual_mAh": model_residual * FARADAY_C_MOL / 3.6,
            "model_ode_residual_to_17mAh_signal_ratio": model_residual / benchmark_mol,
            "model_ode_residual_abs_to_17mAh_signal_ratio": (
                abs(model_residual) / benchmark_mol
            ),
            "total_exchange_s_i_mol": exchange,
            "relative_error_to_s_i": relative_error,
            "near_zero_exchange_pool": near_zero,
            "near_zero_absolute_limit_mol": absolute_limit,
            "diagnostic_passed": bool(passed),
        }
    independent_total = float(sum(actual_deltas.values()))
    return {
        "method": accumulator_audit["method"],
        "inventory_difference_used_as_flux_integral": False,
        "posthoc_flux_inputs_mol": posthoc_fluxes,
        "actual_pool_deltas_mol": actual_deltas,
        "model_ode_accumulator_net_deltas_mol": model_expected,
        "model_ode_accumulator_absolute_exchange_s_i_mol": exchange_amounts,
        "pools": pools,
        "independent_whole_cell_total_lithium_residual_mol": independent_total,
        "independent_whole_cell_total_lithium_passed": bool(
            abs(independent_total) < LI_CLOSURE_LIMIT_MOL
        ),
        "all_pool_diagnostics_passed": bool(
            pools and all(record["diagnostic_passed"] for record in pools.values())
        ),
        "near_zero_pool_rule": "S_i <= 1e-6 mol uses absolute residual < 1e-9 mol",
        "non_near_zero_pool_rule": "relative residual to S_i < 1e-6; also report raw mol and mAh",
        "reversible_plating_signal": {
            "benchmark_mol": benchmark_mol,
            "benchmark_capacity_equivalent_mah": benchmark_mol * FARADAY_C_MOL / 3.6,
        },
    }


def _issue38_ode_flux_gate_residuals(audit: Mapping[str, Any]) -> tuple[list[float], bool]:
    pools = audit.get("pools")
    if not isinstance(pools, Mapping) or not pools:
        raise ValueError("model ODE flux audit has no per-pool records")
    residuals = [
        float(record["model_ode_flux_residual_mol"])
        for record in pools.values()
        if isinstance(record, Mapping) and record.get("model_ode_flux_residual_mol") is not None
    ]
    if len(residuals) != len(pools):
        raise ValueError("model ODE flux audit is missing per-pool residuals")
    whole_cell_residual = float(audit["independent_whole_cell_total_lithium_residual_mol"])
    residuals.append(whole_cell_residual)
    passed = bool(
        audit.get("all_pool_diagnostics_passed") is True
        and all(math.isfinite(value) for value in residuals)
        and abs(whole_cell_residual) < LI_CLOSURE_LIMIT_MOL
    )
    return residuals, passed


def _emit(event: str, **payload: Any) -> None:
    print(
        json.dumps({"event": event, **_json_value(payload)}, separators=(",", ":")),
        flush=True,
    )


def _load_runtime_configs(root: Path):
    from cccv_simulation.config import load_p2d_runtime_config
    from data_processing.mj1_raw_qv import load_config

    sim_cfg, base_cfg, domain_cfg, resolved_sim_cfg = load_p2d_runtime_config(
        root / "configs/joule_mj1_cccv_simulation.json", root=root
    )
    prior_cfg = load_config(root / "configs/sbi_0p1c_prior.json")
    if not resolved_sim_cfg.name == "joule_mj1_cccv_simulation.json":
        raise ValueError("Track A must use configs/joule_mj1_cccv_simulation.json")
    return sim_cfg, base_cfg, domain_cfg, prior_cfg


def _domain_validity(coordinates, prior_config):
    from identification_11d.sbi_0p1c_prior import domain_diagnostics

    report = domain_diagnostics(np.asarray(coordinates, dtype=np.float64)[None, :], prior_config)
    valid = np.asarray(report["valid"], dtype=bool).reshape(-1)
    if valid.size != 1:
        raise ValueError("11D geometric/OCV domain validator returned an invalid shape")
    return bool(valid[0]), report


def _screen_one_candidate(
    *,
    index: int,
    coordinates: Sequence[float],
    prior_config: Mapping[str, Any],
    mechanism_config: Mapping[str, Any],
    p0_log10: Sequence[float],
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
    reference: Mapping[str, Any],
    observed_qv: np.ndarray,
    source_kind: str = PURE_PRIOR_SOURCE_KIND,
    flux_diagnostic_accumulators: bool = False,
) -> dict[str, Any]:
    if source_kind not in {PURE_PRIOR_SOURCE_KIND, CONDITIONED_BRACKET_SOURCE_KIND}:
        raise ValueError("11D candidate source kind is not registered")
    valid, domain_report = _domain_validity(coordinates, prior_config)
    if not valid:
        return {
            "candidate_index": index,
            "sampling_coordinates_11d": [float(value) for value in coordinates],
            "status": "rejected_prior_geometry_or_ocv",
            "geometric_ocv_valid": False,
            "attempted_forward": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    candidate, physical, _mechanism, reservoir = _candidate_parameter_bundle(
        coordinates=coordinates,
        prior_config=prior_config,
        mech_config=mechanism_config,
        p0_log10=p0_log10,
    )
    runner = _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=p0_log10,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=_placeholder_handoff(reservoir.__dict__),
        flux_diagnostic_accumulators=flux_diagnostic_accumulators,
    )
    boundary, handoff, mechanical_lam, ledger = _initial_boundary_and_handoff(
        runner, reservoir.__dict__
    )
    _plan, coupled = _run_anchor_discharge(
        runner=runner,
        candidate=candidate,
        reference=reference,
        boundary=boundary,
        handoff=handoff,
        mechanical_lam_increment_mol=mechanical_lam,
        ec_partial_molar_volume_m3_mol=float(
            domain_config["ec_partial_molar_volume_m3_mol"]
        ),
    )
    if coupled.get("status") != "completed":
        return {
            "candidate_index": index,
            "sampling_coordinates_11d": [float(value) for value in coordinates],
            "physical_parameters_11d": [float(value) for value in physical],
            "status": str(coupled.get("status", "failed")),
            "geometric_ocv_valid": True,
            "attempted_forward": True,
            "whole_cell_lithium_residual_mol": coupled.get(
                "whole_cell_lithium_balance_residual_mol"
            ),
            "failure_message": coupled.get("failure_message"),
            "failure_traceback": coupled.get("failure_traceback"),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }
    q_sim, capacity_error_mah, qv_rmse_v = _raw_qv_score(coupled, observed_qv)
    q_obs = float(observed_qv[-1, 0]) * 3.5
    init_gate = _batch_initial_conservation(coupled, handoff)
    flux_closure = flux_consistent_lithium_closure(
        coupled,
        incoming_handoff=handoff,
        incoming_boundary=boundary,
        mechanical_lam_before_mol=mechanical_lam,
        parameter_values=runner.parameter_values,
        accessible_fraction=boundary.accessible_fraction,
    )
    conservation_gate = _hard_conservation_gate(
        init_gate,
        coupled,
        flux_closure,
        require_flux_closure=bool(flux_diagnostic_accumulators),
    )
    state_info = _handoff_after_coupled_result(coupled)
    return {
        "candidate_index": index,
        "sampling_coordinates_11d": [float(value) for value in coordinates],
        "physical_parameters_11d": [float(value) for value in physical],
        "status": (
            "completed" if conservation_gate["passed"]
            else "rejected_hard_conservation_gate"
        ),
        "geometric_ocv_valid": True,
        "ocv_v": float(np.asarray(domain_report["ocv_v"]).reshape(-1)[0]),
        "attempted_forward": True,
        "q_sim_ah": q_sim,
        "q_obs_ah": q_obs,
        "capacity_error_mah": capacity_error_mah,
        "qv_rmse_v": qv_rmse_v,
        "m1_pass": bool(
            conservation_gate["passed"] and abs(capacity_error_mah) < 5.0
        ),
        "initial_state_conservation": init_gate,
        "flux_consistent_lithium_closure": flux_closure,
        "hard_conservation_gate": conservation_gate,
        "whole_cell_lithium_residual_mol": float(
            coupled["whole_cell_lithium_balance_residual_mol"]
        ),
        "raw_pore_volume_residual_m3": init_gate["raw_pore_volume_residual_m3"],
        "candidate_provenance": {
            "source_kind": source_kind,
            "prior_seed": SEED_11D,
            "prior_candidate_index": index,
            "proposal_role": (
                "stoichiometry_only_ocv_bracket"
                if source_kind == CONDITIONED_BRACKET_SOURCE_KIND
                else "synthetic_prior_screen"
            ),
            "theta_n_source": (
                "synthetic_prior_draw_coordinate_9"
                if source_kind == PURE_PRIOR_SOURCE_KIND
                else "synthetic_prior_draw_coordinate_9_conditioned_on_base_candidate"
            ),
            "theta_p_source": (
                "synthetic_prior_draw_coordinate_10"
                if source_kind == PURE_PRIOR_SOURCE_KIND
                else "brentq_observation_conditioned_to_base_ocv"
            ),
            "source_checkpoint": None,
            "posterior_sha256": None,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        "_runtime": {
            "candidate": candidate,
            "runner": runner,
            "reference": reference,
            "observed_qv": observed_qv,
            "nominal_reservoir": reservoir.__dict__,
            "initial_liquid_inventory_ledger": ledger,
            "boundary": state_info[0],
            "handoff": state_info[1],
            "mechanical_lam_increment_mol": state_info[2],
            "state": state_info[3],
            "state_provenance": state_info[4],
            "coupled_result": coupled,
            "sampling_coordinates_11d": tuple(float(value) for value in coordinates),
            "physical_parameters_11d": tuple(float(value) for value in physical),
        },
    }


def _small_real_dfn_sanity(
    *,
    coordinates: Sequence[float],
    prior_config: Mapping[str, Any],
    mechanism_config: Mapping[str, Any],
    p0_log10: Sequence[float],
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Assemble a full-name 11D candidate and solve one short CPU DFN step."""
    import pybamm
    from cccv_simulation.wetted_domain import ACCESSIBLE_DOMAIN_INPUT
    from identification_7d.fixed_parameters import _EXPECTED_11D_CONFIG_NAMES

    candidate, physical, _mechanism, _reservoir = _candidate_parameter_bundle(
        coordinates=coordinates,
        prior_config=prior_config,
        mech_config=mechanism_config,
        p0_log10=p0_log10,
    )
    runner = _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=p0_log10,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=_placeholder_handoff(candidate.reservoir_state.__dict__),
    )
    experiment = pybamm.Experiment([("Discharge at 0.1C for 5 seconds",)])
    simulation = pybamm.Simulation(
        model=runner.model,
        experiment=experiment,
        parameter_values=runner.parameter_values,
        solver=runner.solver,
        var_pts=runner.var_pts,
    )
    solution = simulation.solve(inputs={ACCESSIBLE_DOMAIN_INPUT: 1.0})
    voltage = np.asarray(solution["Terminal voltage [V]"].entries, dtype=np.float64).reshape(-1)
    time = np.asarray(solution.t, dtype=np.float64).reshape(-1)
    if (
        time.size < 2
        or not np.isfinite(time).all()
        or not np.isfinite(voltage).all()
        or np.any((voltage < 2.5) | (voltage > 4.2))
    ):
        raise ValueError("short 0.1C real DFN sanity trajectory is invalid")
    return {
        "status": "passed",
        "cell_id": CELL_ID,
        "duration_s": float(time[-1] - time[0]),
        "time_sample_count": int(time.size),
        "terminal_voltage_min_v": float(np.min(voltage)),
        "terminal_voltage_max_v": float(np.max(voltage)),
        "parameter_name_count": len(_EXPECTED_11D_CONFIG_NAMES),
        "decoded_parameter_names": list(_EXPECTED_11D_CONFIG_NAMES),
        "physical_parameter_values_11d": [float(value) for value in physical],
        "full_name_11d_parameter_assembly_passed": True,
        "real_dfn_solve_passed": True,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _run_clean_rpt100_tail(
    selected: dict[str, Any],
    *,
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import (
        _negative_jtot_atol_audit_matches_batch,
        nominal_rpt_batch_plan,
    )

    runtime = selected["_runtime"]
    runner = runtime["runner"]
    plan = nominal_rpt_batch_plan(
        RPT_CYCLE, runtime["reference"], anchor_at_0p1c_discharge=True
    )
    boundary, handoff = runtime["boundary"], runtime["handoff"]
    mechanical_lam = runtime["mechanical_lam_increment_mol"]
    state = runtime["state"]
    provenance = runtime["state_provenance"]
    batch_records = [
        {
            "candidate_index": selected.get("candidate_index"),
            "batch_index": 0,
            "kind": "full_discharge",
            "status": runtime["coupled_result"]["status"],
            "step_count": 2,
            "initial_conservation": selected["initial_state_conservation"],
            "flux_consistent_lithium_closure": selected[
                "flux_consistent_lithium_closure"
            ],
            "hard_conservation_gate": selected.get("hard_conservation_gate"),
            "negative_jtot_atol_audit": runtime["coupled_result"]["forward"].get(
                "negative_jtot_atol_audit"
            ),
        }
    ]
    lithium_residuals = [
        float(runtime["coupled_result"]["whole_cell_lithium_balance_residual_mol"])
    ]
    strict_flux_residuals = list(
        selected["flux_consistent_lithium_closure"]["all_strict_lithium_residuals_mol"]
    )
    pore_residuals = [
        float(selected["initial_state_conservation"]["raw_pore_volume_residual_m3"])
    ]
    per_pool_residuals = [selected["initial_state_conservation"]]

    for batch in plan["batches"][1:]:
        incoming_handoff = handoff
        runner = _rebuild_rpt_runner_for_handoff(
            runner,
            candidate=runtime["candidate"],
            solver_config=solver_config,
            domain_config=domain_config,
            handoff=handoff,
            thermal_config=getattr(runner, "thermal_config", None),
        )
        coupled = runner.run_coupled_rpt_batch(
            batch=batch,
            starting_solution=state,
            starting_state_provenance=provenance,
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam,
            ec_partial_molar_volume_m3_mol=float(
                domain_config["ec_partial_molar_volume_m3_mol"]
            ),
        )
        if coupled.get("status") != "completed":
            forward_failure = coupled.get("forward")
            failure_details = {
                "status": coupled.get("status"),
                "failure_message": coupled.get("failure_message"),
                "failure_traceback": coupled.get("failure_traceback"),
                "forward_status": (
                    forward_failure.get("status")
                    if isinstance(forward_failure, Mapping) else None
                ),
                "forward_failure_step_diagnostic": (
                    forward_failure.get("failure_step_diagnostic")
                    if isinstance(forward_failure, Mapping) else None
                ),
                "boundary_update": _json_value(coupled.get("boundary_update")),
                "dryout_observables": _json_value(coupled.get("dryout_observables")),
            }
            raise RuntimeError(
                f"clean RPT100 tail batch {batch['batch_index']} failed: {coupled.get('status')} "
                f"{json.dumps(failure_details, ensure_ascii=False, allow_nan=False)}"
            )
        if runner.negative_jtot_atol_a_m2 is not None and not _negative_jtot_atol_audit_matches_batch(
            coupled["forward"].get("negative_jtot_atol_audit"),
            batch,
            runner.negative_jtot_atol_a_m2,
        ):
            raise ValueError(
                f"clean RPT100 batch {batch['batch_index']} failed named jtot tolerance verification"
            )
        initial_balance = _batch_initial_conservation(coupled, incoming_handoff)
        flux_closure = flux_consistent_lithium_closure(
            coupled,
            incoming_handoff=incoming_handoff,
            incoming_boundary=boundary,
            mechanical_lam_before_mol=mechanical_lam,
            parameter_values=runner.parameter_values,
            accessible_fraction=boundary.accessible_fraction,
        )
        hard_gate = _hard_conservation_gate(
            initial_balance,
            coupled,
            flux_closure,
            require_flux_closure=bool(getattr(runner, "flux_diagnostic_accumulators_enabled", False)),
        )
        if not hard_gate["passed"]:
            raise RuntimeError(
                f"clean RPT100 tail batch {batch['batch_index']} failed hard conservation gate: "
                f"{hard_gate['reasons']}"
            )
        per_pool_residuals.append(initial_balance)
        lithium_residuals.append(float(coupled["whole_cell_lithium_balance_residual_mol"]))
        strict_flux_residuals.extend(
            flux_closure["all_strict_lithium_residuals_mol"]
        )
        pore_residuals.append(float(initial_balance["raw_pore_volume_residual_m3"]))
        boundary, handoff, mechanical_lam, state, provenance = _handoff_after_coupled_result(
            coupled
        )
        batch_records.append({
            "candidate_index": selected.get("candidate_index"),
            "batch_index": int(batch["batch_index"]),
            "kind": str(batch["kind"]),
            "mode_c_rate": float(batch["mode_c_rate"]),
            "soc_index": batch.get("soc_index"),
            "status": coupled["status"],
            "step_count": len(batch["steps"]),
            "whole_cell_lithium_residual_mol": float(
                coupled["whole_cell_lithium_balance_residual_mol"]
            ),
            "initial_conservation": initial_balance,
            "flux_consistent_lithium_closure": flux_closure,
            "hard_conservation_gate": hard_gate,
            "accessible_fraction_exact_pore_mapping": coupled.get(
                "accessible_fraction_exact_pore_mapping"
            ),
            "negative_jtot_atol_audit": coupled["forward"].get(
                "negative_jtot_atol_audit"
            ),
        })
        _emit(
            "rpt100_tail_batch_completed",
            batch_index=batch["batch_index"],
            batch_count=len(batch_records),
            step_count=sum(item["step_count"] for item in batch_records),
        )
    runner = _rebuild_rpt_runner_for_handoff(
        runner,
        candidate=runtime["candidate"],
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=handoff,
        thermal_config=getattr(runner, "thermal_config", None),
    )
    completed_batch_count = len(batch_records)
    completed_step_count = sum(record["step_count"] for record in batch_records)
    completion = {
        "cell_id": CELL_ID,
        "completed_cycle": RPT_CYCLE,
        "rpt_cycle": RPT_CYCLE,
        "completed_event": "rpt100_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": 101,
        "state_kind": "pybamm_solution",
        "protocol_code": runtime["reference"]["protocol_code"],
        "reference_id": runtime["reference"]["reference_id"],
        "source_matched": False,
        "expected_step_count": int(plan["step_count"]),
        "completed_step_count": completed_step_count,
        "expected_batch_count": int(plan["batch_count"]),
        "completed_batch_count": completed_batch_count,
        "conditioned_prefix_not_simulated": True,
        "scope": "conditioned_rpt100_tail",
        "source": "issue38_track_a.clean_cell8_rpt100_rebuild",
        "material_volume_porosity_candidate": True,
    }
    tail = {
        "status": "completed",
        "candidate_index": selected.get("candidate_index"),
        "cell_id": CELL_ID,
        "rpt_cycle": RPT_CYCLE,
        "anchor_at_0p1c_discharge": True,
        "material_volume_porosity_candidate": True,
        "candidate_provenance": dict(selected["candidate_provenance"]),
        "m1_gate": {
            "status": "passed" if selected["m1_pass"] else "failed",
            "m1_pass": bool(selected["m1_pass"]),
            "q_sim_ah": float(selected["q_sim_ah"]),
            "q_obs_ah": float(selected["q_obs_ah"]),
            "e0_mAh": float(selected["capacity_error_mah"]),
            "threshold_mAh": 5.0,
            "comparison": "abs(e0_mAh) < 5.0",
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        "batch_records": batch_records,
        "continuation_state_provenance": completion,
        "initial_liquid_inventory_ledger": runtime["initial_liquid_inventory_ledger"],
        "per_pool_and_total_lithium_residuals": per_pool_residuals,
        "strict_flux_residuals_mol": strict_flux_residuals,
        "conservation_gates": strict_conservation_gates(
            lithium_residuals_mol=_lithium_residuals_for_conservation_gate(
                lithium_residuals,
                strict_flux_residuals,
                flux_is_hard_gate=False,
            ),
            pore_residuals_m3=pore_residuals,
        ),
        "selected_sampling_coordinates_11d": list(runtime["sampling_coordinates_11d"]),
        "selected_physical_parameters_11d": list(runtime["physical_parameters_11d"]),
        "selected_7d_p0_log10": list(runner._runtime_log10_7d_parameters),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        **QUALITY_FLAGS,
        "_checkpoint": {
            "solution": state,
            "boundary": boundary,
            "handoff": handoff,
            "mechanical_lam_increment_mol": mechanical_lam,
            "state_provenance": provenance,
            "runner": runner,
        },
    }
    tail["standalone_tail_validation"] = validate_ai2020_clean_tail(tail)
    return tail


def _atomic_solution_pickle(path: str | Path, solution: Any) -> Path:
    import cloudpickle

    target = Path(path).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"refusing to overwrite native-state artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(f".{target.name}.pending")
    with pending.open("wb") as stream:
        cloudpickle.dump(solution, stream, protocol=cloudpickle.DEFAULT_PROTOCOL)
    os.replace(pending, target)
    return target


def _load_solution_pickle(path: str | Path):
    import cloudpickle

    with Path(path).open("rb") as stream:
        solution = cloudpickle.load(stream)
    import pybamm

    if not isinstance(solution, pybamm.Solution) or not solution.all_models:
        raise TypeError("serialized checkpoint is not a native PyBaMM Solution")
    return solution


def _boundary_payload(boundary, handoff) -> dict[str, Any]:
    return {
        "boundary": _json_value(asdict(boundary)),
        "handoff": _json_value(asdict(handoff)),
    }


def _restore_boundary(payload: Mapping[str, Any]):
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

    raw_boundary = payload["boundary"]
    boundary = AccessibleDomainBoundary(
        accessible_fraction=float(raw_boundary["accessible_fraction"]),
        dry_pore_volume_m3=float(raw_boundary["dry_pore_volume_m3"]),
        local=DryoutBoundary(**raw_boundary["local"]),
        dry_solid_increment=SolidLithiumInventory(**raw_boundary["dry_solid_increment"]),
    )
    raw_handoff = payload["handoff"]
    handoff = WettedDomainHandoff(
        source_fraction=float(raw_handoff["source_fraction"]),
        target_fraction=float(raw_handoff["target_fraction"]),
        source_liquid_lithium_mol=float(raw_handoff["source_liquid_lithium_mol"]),
        target_liquid_lithium_mol=float(raw_handoff["target_liquid_lithium_mol"]),
        target_pore_volume_m3=float(raw_handoff["target_pore_volume_m3"]),
        target_solid_lithium=SolidLithiumInventory(**raw_handoff["target_solid_lithium"]),
    )
    return boundary, handoff


def _rank_candidate(result: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        0 if result.get("m1_pass") is True else 1,
        float(result.get("qv_rmse_v") if result.get("qv_rmse_v") is not None else math.inf),
        abs(float(result.get("capacity_error_mah") if result.get("capacity_error_mah") is not None else math.inf)),
        int(result["candidate_index"]),
    )


def _candidate_public_record(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: _json_value(value)
        for key, value in result.items()
        if key != "_runtime"
    }


def _candidate_indexed_conservation_rows(
    attempts: Sequence[Mapping[str, Any]],
    *,
    run_role: str = "candidate_screen",
) -> list[dict[str, Any]]:
    """Keep every capacity and conservation value attached to its own attempt."""
    rows = []
    for attempt in attempts:
        index = attempt.get("candidate_index")
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            continue
        initial = attempt.get("initial_state_conservation")
        flux = attempt.get("flux_consistent_lithium_closure")
        rows.append({
            "candidate_index": int(index),
            "run_role": run_role,
            "status": attempt.get("status"),
            "capacity_error_mah": attempt.get("capacity_error_mah"),
            "initial_state_conservation": _json_value(initial),
            "whole_cell_total_lithium_residual_mol": attempt.get(
                "whole_cell_lithium_residual_mol"
            ),
            "per_pool_flux_residuals_mol": _json_value(
                flux.get("per_pool_flux_residuals_mol")
                if isinstance(flux, Mapping) else None
            ),
            "all_strict_flux_residuals_mol": _json_value(
                flux.get("all_strict_lithium_residuals_mol")
                if isinstance(flux, Mapping) else None
            ),
            "raw_pore_volume_residual_m3": attempt.get(
                "raw_pore_volume_residual_m3"
            ),
            "hard_conservation_gate": _json_value(
                attempt.get("hard_conservation_gate")
            ),
        })
    return sorted(rows, key=lambda row: (row["candidate_index"], row["run_role"]))


def _rpt_batch_failure_details(coupled: Mapping[str, Any]) -> dict[str, Any]:
    forward = coupled.get("forward")
    if not isinstance(forward, Mapping):
        forward = {}
    return {
        "failure_message": coupled.get("failure_message") or forward.get("failure_message"),
        "failure_traceback": coupled.get("failure_traceback") or forward.get("failure_traceback"),
        "forward_status": forward.get("status"),
        "forward_failure_step_diagnostic": _json_value(
            forward.get("failure_step_diagnostic")
        ),
        "boundary_update": _json_value(coupled.get("boundary_update")),
        "dryout_observables": _json_value(coupled.get("dryout_observables")),
    }


def _manual_rpt_history(
    *,
    runner,
    plan: Mapping[str, Any],
    candidate,
    starting_solution,
    starting_provenance: Mapping[str, Any] | None,
    boundary,
    handoff,
    mechanical_lam_increment_mol: float,
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
    thermal_config: Mapping[str, Any] | None,
    first_batch_parameter_anchor: bool,
    on_step_solution=None,
) -> dict[str, Any]:
    """Execute one frozen RPT plan with no retries and preserve each handoff."""
    from cccv_simulation.rpt_protocol import _negative_jtot_atol_audit_matches_batch

    batches = list(plan["batches"])
    if not batches:
        raise ValueError("RPT plan has no batches")
    if (starting_solution is None) != (starting_provenance is None):
        raise ValueError("parameter anchor must not be mixed with native source provenance")
    records = []
    li_residuals: list[float] = []
    strict_flux_residuals: list[float] = []
    model_flux_audits: list[dict[str, Any]] = []
    pore_residuals: list[float] = []
    step_count = 0
    state = starting_solution
    provenance = None if starting_provenance is None else dict(starting_provenance)
    for index, batch in enumerate(batches):
        incoming_handoff = handoff
        runner = _rebuild_rpt_runner_for_handoff(
            runner,
            candidate=candidate,
            solver_config=solver_config,
            domain_config=domain_config,
            handoff=handoff,
            thermal_config=thermal_config,
        )
        if index == 0 and first_batch_parameter_anchor:
            coupled = runner.run_coupled_rpt100_anchor(
                batch=batch,
                starting_solution=None,
                starting_state_provenance=_rpt100_parameter_provenance(candidate),
                boundary=boundary,
                mechanical_lam_increment_mol=mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=float(
                    domain_config["ec_partial_molar_volume_m3_mol"]
                ),
                allow_non_discharge_parameter_anchor=(batch["kind"] == "pulse_point"),
            )
        else:
            if state is None or provenance is None:
                raise ValueError("later RPT batches require the immediately preceding native state")
            coupled = runner.run_coupled_rpt_batch(
                batch=batch,
                starting_solution=state,
                starting_state_provenance=provenance,
                boundary=boundary,
                mechanical_lam_increment_mol=mechanical_lam_increment_mol,
                ec_partial_molar_volume_m3_mol=float(
                    domain_config["ec_partial_molar_volume_m3_mol"]
                ),
                incoming_protocol_mode=(
                    "counterfactual_cccv"
                    if isinstance(provenance, Mapping)
                    and provenance.get("protocol_mode") == "counterfactual_cccv"
                    else "m_cycle"
                ),
            )
        if coupled.get("status") != "completed":
            failure_details = _rpt_batch_failure_details(coupled)
            return {
                "status": "failed",
                "failed_batch_index": int(batch["batch_index"]),
                **failure_details,
                "completed_batch_count": len(records),
                "completed_step_count": step_count,
                "batch_records": records,
                "strict_flux_residuals_mol": strict_flux_residuals,
                "conservation_gates": strict_conservation_gates(
                    lithium_residuals_mol=li_residuals or [0.0],
                    pore_residuals_m3=pore_residuals or [0.0],
                ),
            }
        if runner.negative_jtot_atol_a_m2 is not None and not _negative_jtot_atol_audit_matches_batch(
            coupled["forward"].get("negative_jtot_atol_audit"),
            batch,
            runner.negative_jtot_atol_a_m2,
        ):
            raise ValueError(
                f"RPT batch {batch['batch_index']} failed named jtot tolerance verification"
            )
        conservation = _batch_initial_conservation(coupled, incoming_handoff)
        flux_closure = flux_consistent_lithium_closure(
            coupled,
            incoming_handoff=incoming_handoff,
            incoming_boundary=boundary,
            mechanical_lam_before_mol=mechanical_lam_increment_mol,
            parameter_values=runner.parameter_values,
            accessible_fraction=boundary.accessible_fraction,
        )
        forward = coupled["forward"]
        solution = forward.get("continuation_solution")
        model = solution.all_models[-1] if solution is not None else None
        accumulator_enabled = bool(
            getattr(model, "_issue38_flux_diagnostic_accumulators", {}).get("enabled")
            if model is not None else False
        )
        ode_flux_audit = None
        if accumulator_enabled:
            ode_flux_audit = _issue38_short_trajectory_flux_audit(
                solution=solution,
                initial_state_audit=forward["initial_state_audit"],
                parameter_values=runner.parameter_values,
            )
            ode_residuals, ode_gate_passed = _issue38_ode_flux_gate_residuals(ode_flux_audit)
            strict_flux_residuals.append(float(
                ode_flux_audit["independent_whole_cell_total_lithium_residual_mol"]
            ))
            model_flux_audits.append(ode_flux_audit)
        else:
            # RPT100's isothermal source/conditioned tail has no registered
            # ODE-accumulator state; its posthoc pool quadrature remains a
            # diagnostic while whole-cell lithium and exact pore gates stay hard.
            ode_gate_passed = None
            strict_flux_residuals.extend(
                flux_closure["all_strict_lithium_residuals_mol"]
            )
        li_residuals.append(float(conservation["whole_cell_lithium_residual_mol"]))
        pore_residuals.append(float(conservation["raw_pore_volume_residual_m3"]))
        step_solution = forward.get("continuation_solution")
        if on_step_solution is not None and step_solution is not None:
            on_step_solution(batch, step_solution)
        record = {
            "batch_index": int(batch["batch_index"]),
            "kind": str(batch["kind"]),
            "mode_c_rate": float(batch["mode_c_rate"]),
            "soc_index": batch.get("soc_index"),
            "status": str(coupled["status"]),
            "step_count": len(batch["steps"]),
            "whole_cell_lithium_residual_mol": float(
                coupled["whole_cell_lithium_balance_residual_mol"]
            ),
            "initial_conservation": conservation,
            "flux_consistent_lithium_closure": flux_closure,
            "model_internal_flux_audit": ode_flux_audit,
            "model_internal_flux_gate_passed": ode_gate_passed,
            "accessible_fraction_exact_pore_mapping": coupled.get(
                "accessible_fraction_exact_pore_mapping"
            ),
            "per_pool_posthoc_flux_is_diagnostic": not accumulator_enabled,
            "negative_jtot_atol_audit": coupled["forward"].get(
                "negative_jtot_atol_audit"
            ),
        }
        if batch.get("kind") == "full_discharge":
            record["discharge_capacity_components"] = _discharge_capacity_components(
                coupled["forward"].get("step_results", [])
            )
        if thermal_config is not None:
            record["thermal_parameter_audit"] = forward.get("thermal_parameter_audit")
            record["thermal_state_handoff_audit"] = forward.get("thermal_state_handoff_audit")
        records.append(record)
        step_count += record["step_count"]
        boundary, handoff, mechanical_lam_increment_mol, state, provenance = (
            _handoff_after_coupled_result(coupled)
        )
        _emit(
            "rpt_batch_completed",
            rpt_cycle=batch["rpt_cycle"],
            batch_index=batch["batch_index"],
            completed_batch_count=len(records),
            completed_step_count=step_count,
        )
    completion = {
        "cell_id": int(plan["batches"][0]["cell_id"]),
        "completed_cycle": int(plan["rpt_cycle"]),
        "rpt_cycle": int(plan["rpt_cycle"]),
        "completed_event": f"rpt{plan['rpt_cycle']}_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "completed_mode_rates": [0.1, 0.5],
        "next_m_cycle": int(plan["rpt_cycle"]) + 1,
        "state_kind": "pybamm_solution",
        "protocol_code": plan["batches"][0]["history_code"],
        "reference_id": plan["reference_id"],
        "source_matched": False,
        "expected_step_count": int(plan["step_count"]),
        "completed_step_count": step_count,
        "expected_batch_count": int(plan["batch_count"]),
        "completed_batch_count": len(records),
        "conditioned_prefix_not_simulated": False,
        "scope": (
            "parameter_anchor_full_rpt"
            if first_batch_parameter_anchor
            else "full_nominal_rpt"
        ),
        "source": "issue38_track_a.manual_full_rpt",
        "parameter_anchor_initial_batch": bool(first_batch_parameter_anchor),
        "preparation_prefix_reconstructed": False,
        "material_volume_porosity_candidate": True,
        "thermal_config": None if thermal_config is None else dict(thermal_config),
    }
    flux_gate_flags = [
        record.get("model_internal_flux_gate_passed") for record in records
    ]
    has_model_flux_gate = any(flag is not None for flag in flux_gate_flags)
    all_batches_have_model_flux_gate = bool(flux_gate_flags) and all(
        flag is not None for flag in flux_gate_flags
    )
    conservation = strict_conservation_gates(
        lithium_residuals_mol=_lithium_residuals_for_conservation_gate(
            li_residuals,
            strict_flux_residuals,
            flux_is_hard_gate=all_batches_have_model_flux_gate,
        ),
        pore_residuals_m3=pore_residuals,
    )
    model_flux_gate_passed = (
        None
        if not has_model_flux_gate
        else all_batches_have_model_flux_gate
        and all(flag is True for flag in flux_gate_flags)
    )
    if has_model_flux_gate and model_flux_gate_passed is not True:
        conservation["lithium_closure_passed"] = False
    conservation["model_internal_flux_gate_required"] = all_batches_have_model_flux_gate
    conservation["model_internal_flux_gate_passed"] = model_flux_gate_passed
    conservation["posthoc_per_pool_flux_is_diagnostic"] = not all_batches_have_model_flux_gate
    return {
        "status": "completed",
        "full_rpt_protocol_complete": True,
        "batch_records": records,
        "continuation_solution": state,
        "continuation_state_provenance": completion,
        "final_boundary": boundary,
        "final_handoff": handoff,
        "mechanical_lam_increment_mol": mechanical_lam_increment_mol,
        "strict_flux_residuals_mol": strict_flux_residuals,
        "model_internal_flux_diagnostics_passed": bool(model_flux_audits)
        and all(audit.get("all_pool_diagnostics_passed") is True for audit in model_flux_audits),
        "model_internal_flux_audit_count": len(model_flux_audits),
        "completed_batch_count": len(records),
        "completed_step_count": step_count,
        "conservation_gates": conservation,
    }


def _solve_stoichiometry_coordinate(
    *,
    base_coordinates: Sequence[float],
    trial_theta_n: float,
    prior_config: Mapping[str, Any],
    target_ocv_v: float,
) -> tuple[float, ...] | None:
    """Find theta-p in its registered interval at the base OCV, without clipping."""
    from scipy.optimize import brentq
    from identification_11d.sbi_0p1c_prior import domain_diagnostics

    coords = np.asarray(base_coordinates, dtype=np.float64).copy()
    coords[9] = float(trial_theta_n)
    theta_p_spec = prior_config["prior"]["parameters"][10]
    low, high = float(theta_p_spec["low"]), float(theta_p_spec["high"])

    def residual(theta_p):
        point = coords.copy()
        point[10] = float(theta_p)
        diag = domain_diagnostics(point[None, :], prior_config)
        return float(np.asarray(diag["ocv_v"], dtype=np.float64).reshape(-1)[0]) - target_ocv_v

    f_low, f_high = residual(low), residual(high)
    if not math.isfinite(f_low) or not math.isfinite(f_high) or f_low * f_high > 0:
        return None
    try:
        coords[10] = float(brentq(residual, low, high, xtol=1e-13, rtol=1e-13, maxiter=100))
    except (ValueError, RuntimeError):
        return None
    valid, _ = _domain_validity(coords, prior_config)
    if not valid:
        return None
    return tuple(float(value) for value in coords)


def _solution_series(solution, variable_name: str, *, expected_time_count: int | None = None) -> np.ndarray:
    try:
        raw = np.asarray(solution[variable_name].entries, dtype=np.float64)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise ValueError(f"required thermal/plating variable is unavailable: {variable_name}") from error
    if not np.isfinite(raw).all():
        raise ValueError(f"thermal/plating variable is nonfinite: {variable_name}")
    if expected_time_count is not None:
        if raw.size == 1:
            return np.full(expected_time_count, float(raw.reshape(-1)[0]), dtype=np.float64)
        if raw.shape[-1] == expected_time_count:
            return np.mean(raw.reshape(-1, expected_time_count), axis=0)
        if raw.size == expected_time_count:
            return raw.reshape(-1)
        raise ValueError(f"thermal/plating variable time axis differs: {variable_name}")
    return raw


def thermal_and_plating_step_diagnostics(
    solution,
    *,
    thermal_config: Mapping[str, Any],
    accessible_fraction: float = 1.0,
    dead_lithium_decay_constant_s: float | None = None,
    sei_reference_thickness_m: float | None = None,
) -> dict[str, Any]:
    """Return stepwise heat closure and signed reversible plating flux integrals."""
    from configs.cell_specs.lg_mj1_spec import AREA, L_N

    fraction = float(accessible_fraction)
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("thermal/plating diagnostic requires a wetted fraction in (0, 1]")
    times = np.asarray(solution.t, dtype=np.float64).reshape(-1)
    if times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("thermal/plating step requires at least two increasing time samples")
    temperature = _solution_series(solution, TEMPERATURE_VARIABLE, expected_time_count=times.size)
    heat_generation = _solution_series(
        solution, HEAT_GENERATION_VARIABLE, expected_time_count=times.size
    )
    model = None
    try:
        model = solution.all_models[-1]
    except (AttributeError, IndexError, TypeError):
        pass
    model_variables = getattr(model, "variables", {}) if model is not None else {}
    model_options = dict(getattr(model, "options", {}) or {}) if model is not None else {}
    contact_option = model_options.get("contact resistance", "false")
    contact_disabled_by_option = contact_option in (False, "false", None)
    if HEAT_CONTACT_VARIABLE in model_variables:
        contact_heating = _solution_series(
            solution, HEAT_CONTACT_VARIABLE, expected_time_count=times.size
        )
        contact_variable_present = True
        contact_zero_asserted = bool(np.all(contact_heating == 0.0))
        if contact_disabled_by_option and not contact_zero_asserted:
            raise ValueError(
                "contact-resistance heating must be exactly zero when the model option is disabled"
            )
    else:
        if not contact_disabled_by_option:
            raise ValueError(
                "contact-resistance heating is absent from an enabled thermal model"
            )
        contact_heating = np.zeros(times.size, dtype=np.float64)
        contact_variable_present = False
        contact_zero_asserted = True
        contact_disabled_by_option = True
    cooling = _solution_series(solution, HEAT_COOLING_VARIABLE, expected_time_count=times.size)
    thermal_volume = _solution_series(
        solution, HEAT_VOLUME_VARIABLE, expected_time_count=times.size
    )
    if np.any(thermal_volume <= 0) or not np.allclose(
        thermal_volume,
        float(thermal_config["cell_volume_m3"]),
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("cell thermal volume must remain the physical full-cell volume")
    heat_rate_w = (
        fraction * heat_generation + contact_heating + cooling
    ) * thermal_volume
    integrated_heat_j = float(np.trapezoid(heat_rate_w, times))
    absolute_heat_j = float(
        np.trapezoid(
            (
                fraction * np.abs(heat_generation)
                + np.abs(contact_heating)
                + np.abs(cooling)
            ) * thermal_volume,
            times,
        )
    )
    stored_energy_change_j = float(
        thermal_config["cell_heat_capacity_j_k"] * (temperature[-1] - temperature[0])
    )
    heat_residual_j = stored_energy_change_j - integrated_heat_j
    heat_balance_threshold_j = min(
        0.0421,
        max(0.00421, 1e-3 * absolute_heat_j),
    )

    phi = np.asarray(solution[PLATING_PHI_VARIABLE].entries, dtype=np.float64)
    sei = np.asarray(solution[PLATING_SEI_ETA_VARIABLE].entries, dtype=np.float64)
    if not np.isfinite(phi).all() or not np.isfinite(sei).all():
        raise ValueError("local potential or SEI overpotential contains nonfinite samples")
    eta = -(phi + sei)
    plating_jv = _solution_series(
        solution, PLATING_JV_VARIABLE, expected_time_count=times.size
    )
    if plating_jv.shape != times.shape:
        raise ValueError("X-averaged plating current and time axes differ")
    physical_active_volume = fraction * float(AREA) * float(L_N)
    deposition_rate = np.maximum(-plating_jv, 0.0) * physical_active_volume / FARADAY_C_MOL
    stripping_rate = np.maximum(plating_jv, 0.0) * physical_active_volume / FARADAY_C_MOL
    deposition_mol = float(np.trapezoid(deposition_rate, times))
    stripping_mol = float(np.trapezoid(stripping_rate, times))
    dead_conversion_mol = None
    if (dead_lithium_decay_constant_s is None) != (sei_reference_thickness_m is None):
        raise ValueError("dead-lithium conversion requires both gamma0 and L_SEI,ref")
    if dead_lithium_decay_constant_s is not None:
        gamma0 = float(dead_lithium_decay_constant_s)
        lref = float(sei_reference_thickness_m)
        if not math.isfinite(gamma0) or gamma0 < 0 or not math.isfinite(lref) or lref <= 0:
            raise ValueError("dead-lithium conversion parameters must be physical")
        try:
            sei_var = solution["Negative SEI thickness [m]"]
            plated_var = solution["Negative lithium plating concentration [mol.m-3]"]
            sei = np.asarray(sei_var.entries, dtype=np.float64)
            plated = np.asarray(plated_var.entries, dtype=np.float64)
        except (KeyError, TypeError, AttributeError, ValueError) as error:
            raise ValueError("dead-lithium flux requires local SEI and plated-lithium fields") from error
        if sei.ndim == 1:
            sei = sei.reshape(-1, times.size)
        if plated.ndim == 1:
            plated = plated.reshape(-1, times.size)
        if (
            sei.ndim != 2
            or plated.shape != sei.shape
            or sei.shape[1] != times.size
            or not np.isfinite(sei).all()
            or not np.isfinite(plated).all()
            or np.any(sei <= 0)
        ):
            raise ValueError("local SEI/plated-lithium profiles have invalid shape or values")
        try:
            model = solution.all_models[-1]
            mesh = getattr(model, "mesh", None)
            mesh_domain = mesh["negative electrode"] if mesh is not None else None
        except (AttributeError, IndexError, KeyError, TypeError) as error:
            raise ValueError("dead-lithium flux requires the negative-electrode DFN mesh") from error
        from cccv_simulation.dryout_observables import _normalized_axial_weights

        axial_weights = _normalized_axial_weights(
            sei.shape[0], sei_var, plated_var, mesh_domain,
            submesh_name="negative electrode", model=model,
        )
        dead_rate_mol_s = fraction * AREA * L_N * (
            axial_weights @ ((gamma0 * lref / sei) * plated)
        )
        dead_conversion_mol = float(np.trapezoid(dead_rate_mol_s, times))
    if not all(math.isfinite(value) for value in (deposition_mol, stripping_mol, heat_residual_j)):
        raise ValueError("integrated heat or plating diagnostics are nonfinite")
    if dead_conversion_mol is not None and not math.isfinite(dead_conversion_mol):
        raise ValueError("integrated dead-lithium conversion is nonfinite")
    return {
        "time_start_s": float(times[0]),
        "time_end_s": float(times[-1]),
        "temperature_start_k": float(temperature[0]),
        "temperature_end_k": float(temperature[-1]),
        "temperature_min_k": float(np.min(temperature)),
        "temperature_max_k": float(np.max(temperature)),
        "heat_capacity_j_k": float(thermal_config["cell_heat_capacity_j_k"]),
        "cell_volume_m3": float(thermal_config["cell_volume_m3"]),
        "cooling_area_m2": float(thermal_config["cooling_area_m2"]),
        "heat_transfer_coefficient_w_m2_k": float(
            thermal_config["heat_transfer_coefficient_w_m2_k"]
        ),
        "stored_energy_change_j": stored_energy_change_j,
        "integrated_heat_plus_cooling_j": integrated_heat_j,
        "integrated_contact_resistance_heating_j": float(
            np.trapezoid(contact_heating * thermal_volume, times)
        ),
        "contact_resistance_heating_variable_present": contact_variable_present,
        "contact_resistance_heating_zero_asserted": contact_zero_asserted,
        "contact_resistance_disabled_by_model_option": contact_disabled_by_option,
        "contact_resistance_heating_enabled_by_model_option": not contact_disabled_by_option,
        "heat_balance_residual_j": heat_residual_j,
        "heat_balance_threshold_j": heat_balance_threshold_j,
        "absolute_heat_integral_j": absolute_heat_j,
        "heat_balance_passed": bool(abs(heat_residual_j) < heat_balance_threshold_j),
        "heat_balance_identity": (
            "C_cell*dT = integral(f_wet*Q_gen + Q_contact + Q_cool); "
            "PyBaMM cooling remains signed"
        ),
        "wet_fraction_applied_to_generation_once": True,
        "cooling_and_cell_capacity_scaled_with_wetting": False,
        "local_phi_s_minus_phi_e_min_v": float(np.min(phi)),
        "local_phi_s_minus_phi_e_max_v": float(np.max(phi)),
        "sei_included_plating_overpotential_min_v": float(np.min(eta)),
        "sei_included_plating_overpotential_max_v": float(np.max(eta)),
        "negative_sei_included_overpotential_observed": bool(np.any(eta < 0.0)),
        "deposition_flux_integral_mol": deposition_mol,
        "stripping_flux_integral_mol": stripping_mol,
        "dead_lithium_conversion_integral_mol": dead_conversion_mol,
        "dead_lithium_conversion_formula": (
            "integral((gamma0*L_SEI,ref/L_SEI)*c_plated dV_wet dt)"
            if dead_conversion_mol is not None else None
        ),
        "plating_current_sign_convention": "negative=deposition, positive=stripping",
        "integrated_accessible_volume_m3": physical_active_volume,
        "wetted_fraction_applied_to_area_more_than_once": False,
    }


def _initial_placeholder_runner(
    *,
    candidate,
    p0_log10,
    solver_config,
    domain_config,
    reservoir_state,
    thermal_config=None,
    output_period_s=None,
    flux_diagnostic_accumulators=False,
):
    runner = _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=p0_log10,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=_placeholder_handoff(reservoir_state.__dict__),
        thermal_config=thermal_config,
        output_period_s=output_period_s,
        flux_diagnostic_accumulators=flux_diagnostic_accumulators,
    )
    return runner


def _wave1a1_candidate_budget(
    *,
    data_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Cleanly screen 24 prior proposals plus eight bounded stoichiometry probes."""
    from cccv_simulation.wetted_domain_forward import (
        _THERMAL_REFERENCE_TEMPERATURE_K,
    )
    from identification_11d.sbi_0p1c_prior import sample_prior
    from identification_7d.prior import load_li2025_7d_prior

    root = Path(__file__).resolve().parents[2]
    sim_cfg, base_cfg, domain_cfg, prior_cfg = _load_runtime_configs(root)
    observed_qv, qv_path = load_cell8_rpt100_qv(data_root)
    reference = load_cell8_fresh_reference(data_root)
    p0_specs = load_li2025_7d_prior(root / "configs/internal/joule_mj1_7d_prior_margins.json")
    p0 = tuple(float(spec.mode) for spec in p0_specs)
    draws, sampling_report = sample_prior(prior_cfg, SEED_CANDIDATE_COUNT, seed=SEED_11D)
    small_real_dfn_sanity = _small_real_dfn_sanity(
        coordinates=draws[0],
        prior_config=prior_cfg,
        mechanism_config=base_cfg,
        p0_log10=p0,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
    )
    attempts: list[dict[str, Any]] = []
    best_completed: dict[str, Any] | None = None

    def run_attempt(index: int, coordinates: Sequence[float], role: str) -> dict[str, Any]:
        source_kind = _candidate_source_kind_for_proposal(role)
        try:
            result = _screen_one_candidate(
                index=index,
                coordinates=coordinates,
                prior_config=prior_cfg,
                mechanism_config=base_cfg,
                p0_log10=p0,
                solver_config=sim_cfg["solver"],
                domain_config=domain_cfg,
                reference=reference,
                observed_qv=observed_qv,
                source_kind=source_kind,
            )
            result["proposal_role"] = role
            return result
        except Exception as error:
            return {
                "candidate_index": index,
                "sampling_coordinates_11d": [float(value) for value in coordinates],
                "proposal_role": role,
                "status": "forward_error",
                "attempted_forward": True,
                "failure_message": f"{type(error).__name__}: {error}",
                "failure_traceback": __import__("traceback").format_exc(),
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

    # The fixed 32 prior proposals are split into an initial screen and a
    # stoichiometry-only bracket.  The latter reuses only the two registered
    # theta proposals from each draw and keeps the other nine axes frozen.
    for index in range(24):
        attempt = run_attempt(index, draws[index], "synthetic_prior_screen")
        attempts.append(_candidate_public_record(attempt))
        if attempt.get("status") == "completed" and (
            best_completed is None or _rank_candidate(attempt) < _rank_candidate(best_completed)
        ):
            best_completed = attempt
        else:
            attempt.pop("_runtime", None)
        _emit(
            "rpt100_prior_candidate_screened",
            candidate_index=index,
            status=attempt.get("status"),
            m1_pass=attempt.get("m1_pass"),
            capacity_error_mah=attempt.get("capacity_error_mah"),
            qv_rmse_v=attempt.get("qv_rmse_v"),
        )

    bracket_base = best_completed
    bracket_base_coordinates = (
        np.asarray(bracket_base["_runtime"]["sampling_coordinates_11d"], dtype=np.float64)
        if bracket_base is not None
        else None
    )
    if bracket_base is not None:
        base_diag_valid, base_diag = _domain_validity(bracket_base_coordinates, prior_cfg)
        base_ocv = float(np.asarray(base_diag["ocv_v"]).reshape(-1)[0]) if base_diag_valid else None
    else:
        base_ocv = None
    for offset, proposal in enumerate(draws[24:], start=24):
        if bracket_base_coordinates is None or base_ocv is None:
            attempts.append({
                "candidate_index": offset,
                "status": "not_run_no_valid_bracket_seed",
                "proposal_role": "stoichiometry_only_ocv_bracket",
                "attempted_forward": False,
            })
            continue
        # Use the prior proposal's theta_n coordinate and solve theta_p inside
        # its registered interval to retain the selected seed's OCV. The other
        # nine axes stay frozen; every point then passes the joint geometry/OCV
        # domain check without clipping.
        trial = _solve_stoichiometry_coordinate(
            base_coordinates=bracket_base_coordinates,
            trial_theta_n=float(proposal[9]),
            prior_config=prior_cfg,
            target_ocv_v=float(base_ocv),
        )
        if trial is None:
            attempts.append({
                "candidate_index": offset,
                "status": "rejected_no_valid_ocv_matched_theta_p",
                "proposal_role": "stoichiometry_only_ocv_bracket",
                "attempted_forward": False,
                "theta_n_proposal": float(proposal[9]),
                "bracket_base_ocv_v": base_ocv,
            })
            continue
        valid, domain_report = _domain_validity(trial, prior_cfg)
        if not valid:
            attempts.append({
                "candidate_index": offset,
                "sampling_coordinates_11d": trial.tolist(),
                "proposal_role": "stoichiometry_only_ocv_bracket",
                "status": "rejected_prior_geometry_or_ocv",
                "geometric_ocv_valid": False,
                "attempted_forward": False,
            })
            continue
        attempt = run_attempt(offset, trial, "stoichiometry_only_ocv_bracket")
        attempt["bracket_seed_ocv_v"] = base_ocv
        attempt["bracket_seed_capacity_error_mah"] = float(
            bracket_base["capacity_error_mah"]
        )
        attempt["bracket_theta_n"] = float(trial[9])
        attempt["bracket_theta_p_ocv_matched"] = float(trial[10])
        attempt["bracket_trial_ocv_v"] = float(
            np.asarray(domain_report["ocv_v"]).reshape(-1)[0]
        )
        attempts.append(_candidate_public_record(attempt))
        if attempt.get("status") == "completed" and (
            best_completed is None or _rank_candidate(attempt) < _rank_candidate(best_completed)
        ):
            if best_completed is not None:
                best_completed.pop("_runtime", None)
            best_completed = attempt
        else:
            attempt.pop("_runtime", None)
        _emit(
            "rpt100_stoichiometry_candidate_screened",
            candidate_index=offset,
            status=attempt.get("status"),
            m1_pass=attempt.get("m1_pass"),
            capacity_error_mah=attempt.get("capacity_error_mah"),
            qv_rmse_v=attempt.get("qv_rmse_v"),
        )

    m1_candidates = [
        record for record in attempts
        if record.get("status") == "completed" and record.get("m1_pass") is True
    ]
    selected = best_completed if best_completed and best_completed.get("m1_pass") is True else None
    return {
        "root": root,
        "sim_cfg": sim_cfg,
        "base_cfg": base_cfg,
        "domain_cfg": domain_cfg,
        "prior_cfg": prior_cfg,
        "p0_specs": p0_specs,
        "p0_log10": p0,
        "observed_qv": observed_qv,
        "observed_qv_path": qv_path,
        "reference": reference,
        "sampling_report": sampling_report,
        "attempts": attempts,
        "selected": selected,
        "completed_attempt_count": sum(row.get("status") == "completed" for row in attempts),
        "m1_pass_count": len(m1_candidates),
        "prior_draw_count": int(draws.shape[0]),
        "screen_role_counts": {
            "synthetic_prior_screen": 24,
            "stoichiometry_only_ocv_bracket": 8,
        },
        "initial_temperature_k": _THERMAL_REFERENCE_TEMPERATURE_K,
        "small_real_dfn_sanity": small_real_dfn_sanity,
    }


def _tail_checkpoint_payload(
    tail: Mapping[str, Any], *, checkpoint: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if checkpoint is None:
        checkpoint = tail["_checkpoint"]
    return {
        "schema_version": 1,
        "contract_digest": CONTRACT_DIGEST,
        "run_id": RUN_ID,
        "round": ROUND,
        "cell_id": CELL_ID,
        "rpt_cycle": RPT_CYCLE,
        "state_kind": "native_pybamm_solution",
        "state_provenance": checkpoint["state_provenance"],
        "candidate": {
            "candidate_index": tail.get("candidate_index"),
            "sampling_coordinates_11d": tail["selected_sampling_coordinates_11d"],
            "seven_d_p0_log10": tail["selected_7d_p0_log10"],
            "source_kind": tail["candidate_provenance"]["source_kind"],
            "proposal_role": tail["candidate_provenance"]["proposal_role"],
            "theta_p_source": tail["candidate_provenance"]["theta_p_source"],
            "source_checkpoint": None,
            "posterior_sha256": None,
            "parameter_truth_available": False,
        },
        **_boundary_payload(checkpoint["boundary"], checkpoint["handoff"]),
        "mechanical_lam_increment_mol": float(checkpoint["mechanical_lam_increment_mol"]),
        "continuation_state_provenance": tail["continuation_state_provenance"],
        "initial_liquid_inventory_ledger": tail["initial_liquid_inventory_ledger"],
        "material_volume_porosity_candidate": True,
        "thermal_mode": "isothermal",
        "quality_flags": dict(QUALITY_FLAGS),
    }


def run_wave1a1(
    *,
    data_root: str | Path,
    output_dir: str | Path,
    physical_regression_result: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the clean RPT100 rebuild, 10M isothermal chain, and full RPT110."""
    data_root_path = Path(data_root).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    allowed_existing = {
        "1a1_round5_physical_regressions.json",
        "1a1_slurm_intent.json",
        "1a1_1a2_slurm_intent.json",
        "1a2_slurm_intent.json",
    }
    if output.exists() and any(path.name not in allowed_existing for path in output.iterdir()):
        raise FileExistsError(f"refusing to reuse nonempty Track A Wave 1A output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    try:
        screen = _wave1a1_candidate_budget(data_root=data_root_path, output_dir=output)
    except Exception as error:
        failure = {
            "status": "small_real_dfn_or_candidate_setup_failed",
            "task_id": "subtask-r2-track-a-physics-and-wave1b",
            "work_item": "1A-1",
            "exception_type": type(error).__name__,
            "failure_message": str(error),
            "failure_traceback": __import__("traceback").format_exc(),
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "all_wave1a1_gates_passed": False,
        }
        atomic_json(output / "1a1_summary.json", failure)
        return failure
    candidates = list(screen["attempts"])
    selected = screen["selected"]
    if selected is None:
        conservation_rejections = sum(
            row.get("status") == "rejected_hard_conservation_gate"
            for row in candidates
        )
        summary = {
            "status": (
                "candidate_conservation_gate_failed"
                if conservation_rejections
                else "m1_replay_gate_failed"
            ),
            "task_id": "subtask-r2-track-a-physics-and-wave1b",
            "work_item": "1A-1",
            "cell_id": CELL_ID,
            "rpt_cycle": RPT_CYCLE,
            "candidate_budget": screen["prior_draw_count"],
            "conservation_rejected_candidate_count": conservation_rejections,
            "completed_candidate_count": screen["completed_attempt_count"],
            "m1_pass_count": screen["m1_pass_count"],
            "candidate_screens": candidates,
            "candidate_indexed_conservation_results": (
                _candidate_indexed_conservation_rows(candidates)
            ),
            "physical_regression_result": (
                None if physical_regression_result is None else dict(physical_regression_result)
            ),
            "screening": {
                "sampling": "pure_synthetic_sample_prior",
                "seed": SEED_11D,
                "proposal_count": screen["prior_draw_count"],
                "proposal_acceptance": screen["sampling_report"],
                "prior_config": "configs/sbi_0p1c_prior.json",
                "observation_path": str(screen["observed_qv_path"]),
                "selection": "M1_pass_then_lowest_cell8_RPT100_QV_RMSE",
            },
            "small_real_dfn_sanity": screen["small_real_dfn_sanity"],
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "all_wave1a_gates_passed": False,
        }
        atomic_json(output / "1a1_summary.json", summary)
        return summary

    selected_index = int(selected["candidate_index"])
    independent_replay = _screen_one_candidate(
        index=selected_index,
        coordinates=selected["_runtime"]["sampling_coordinates_11d"],
        prior_config=screen["prior_cfg"],
        mechanism_config=screen["base_cfg"],
        p0_log10=screen["p0_log10"],
        solver_config=screen["sim_cfg"]["solver"],
        domain_config=screen["domain_cfg"],
        reference=screen["reference"],
        observed_qv=screen["observed_qv"],
        source_kind=selected["candidate_provenance"]["source_kind"],
    )
    if independent_replay.get("status") != "completed" or independent_replay.get("m1_pass") is not True:
        replay_gate = independent_replay.get("hard_conservation_gate")
        summary = {
            "status": (
                "independent_conservation_gate_failed"
                if not isinstance(replay_gate, Mapping) or replay_gate.get("passed") is not True
                else "independent_m1_replay_failed"
            ),
            "task_id": "subtask-r2-track-a-physics-and-wave1b",
            "work_item": "1A-1",
            "selected_candidate": _candidate_public_record(selected),
            "independent_m1_replay": _candidate_public_record(independent_replay),
            "candidate_screens": candidates,
            "physical_regression_result": (
                None if physical_regression_result is None else dict(physical_regression_result)
            ),
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "all_wave1a1_gates_passed": False,
        }
        atomic_json(output / "1a1_summary.json", summary)
        return summary
    selected = independent_replay

    sim_cfg, base_cfg, domain_cfg, _prior_cfg = (
        screen["sim_cfg"], screen["base_cfg"], screen["domain_cfg"], screen["prior_cfg"]
    )
    tail = _run_clean_rpt100_tail(
        selected,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
    )
    checkpoint = tail.pop("_checkpoint")
    tail["_checkpoint"] = checkpoint
    state = checkpoint["solution"]
    state_path = _atomic_solution_pickle(output / "cell8_rpt100_isothermal_anchor.pkl", state)
    reloaded = _load_solution_pickle(state_path)
    original_y = np.asarray(state.last_state.y, dtype=np.float64)
    reloaded_y = np.asarray(reloaded.last_state.y, dtype=np.float64)
    reload_difference = float(np.max(np.abs(original_y - reloaded_y)))
    reload_passed = bool(np.array_equal(original_y, reloaded_y))
    checkpoint_metadata = _tail_checkpoint_payload(tail)
    checkpoint_metadata["state_path"] = str(state_path)
    checkpoint_metadata["reload_max_abs_native_state_difference"] = reload_difference
    checkpoint_metadata["reload_exact_native_state_passed"] = reload_passed
    atomic_json(output / "cell8_rpt100_checkpoint.json", checkpoint_metadata)

    runner = checkpoint["runner"]
    boundary = checkpoint["boundary"]
    handoff = checkpoint["handoff"]
    mechanical_lam = checkpoint["mechanical_lam_increment_mol"]
    state = reloaded.last_state
    state_provenance = dict(tail["continuation_state_provenance"])
    m_cycle_records = []
    lithium_residuals = [
        float(record["whole_cell_lithium_residual_mol"])
        for record in tail["batch_records"]
    ]
    strict_flux_residuals = list(tail["strict_flux_residuals_mol"])
    pore_residuals = [
        float(record["initial_conservation"]["raw_pore_volume_residual_m3"])
        for record in tail["batch_records"]
    ]
    m_cycle_runtime_seconds = []
    for cycle in range(101, 111):
        incoming_handoff = handoff
        runner = _rebuild_rpt_runner_for_handoff(
            runner,
            candidate=selected["_runtime"]["candidate"],
            solver_config=sim_cfg["solver"],
            domain_config=domain_cfg,
            handoff=handoff,
            thermal_config=None,
        )
        cycle_start = __import__("time").perf_counter()
        coupled = runner.run_coupled_m_cycle(
            cycle_number=cycle,
            starting_solution=state,
            starting_state_provenance=state_provenance,
            boundary=boundary,
            mechanical_lam_increment_mol=mechanical_lam,
            ec_partial_molar_volume_m3_mol=float(
                domain_cfg["ec_partial_molar_volume_m3_mol"]
            ),
            cell_id=CELL_ID,
            protocol_code="M",
            history_code="DMMMM",
            allow_counterfactual_transition=True,
        )
        if coupled.get("status") != "completed":
            raise RuntimeError(f"isothermal M cycle {cycle} failed: {coupled.get('status')}")
        m_cycle_runtime_seconds.append(__import__("time").perf_counter() - cycle_start)
        conservation = _batch_initial_conservation(coupled, incoming_handoff)
        flux_closure = flux_consistent_lithium_closure(
            coupled,
            incoming_handoff=incoming_handoff,
            incoming_boundary=boundary,
            mechanical_lam_before_mol=mechanical_lam,
            parameter_values=runner.parameter_values,
            accessible_fraction=boundary.accessible_fraction,
        )
        strict_flux_residuals.extend(
            flux_closure["all_strict_lithium_residuals_mol"]
        )
        lithium_residuals.append(
            float(coupled["whole_cell_lithium_balance_residual_mol"])
        )
        pore_residuals.append(float(conservation["raw_pore_volume_residual_m3"]))
        boundary, handoff, mechanical_lam, state, state_provenance = (
            _handoff_after_coupled_result(coupled)
        )
        m_cycle_records.append({
            "candidate_index": selected.get("candidate_index"),
            "cycle_number": cycle,
            "protocol_code": "M",
            "protocol_mode": "counterfactual_cccv",
            "whole_cell_lithium_residual_mol": float(
                coupled["whole_cell_lithium_balance_residual_mol"]
            ),
            "initial_conservation": conservation,
            "flux_consistent_lithium_closure": flux_closure,
        })
        _emit("isothermal_m_cycle_completed", cycle_number=cycle)
    full_rpt_runner = _initial_placeholder_runner(
        candidate=selected["_runtime"]["candidate"],
        p0_log10=screen["p0_log10"],
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=selected["_runtime"]["candidate"].reservoir_state,
    )
    full_rpt_boundary, full_rpt_handoff, full_rpt_lam, full_rpt_ledger = (
        _initial_boundary_and_handoff(
            full_rpt_runner,
            selected["_runtime"]["candidate"].reservoir_state.__dict__,
        )
    )
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    full_rpt_plan = nominal_rpt_batch_plan(
        RPT_CYCLE, screen["reference"], anchor_at_0p1c_discharge=False
    )
    rpt_start = __import__("time").perf_counter()
    full_rpt = _manual_rpt_history(
        runner=full_rpt_runner,
        plan=full_rpt_plan,
        candidate=selected["_runtime"]["candidate"],
        starting_solution=None,
        starting_provenance=None,
        boundary=full_rpt_boundary,
        handoff=full_rpt_handoff,
        mechanical_lam_increment_mol=full_rpt_lam,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        thermal_config=None,
        first_batch_parameter_anchor=True,
    )
    full_rpt_elapsed = __import__("time").perf_counter() - rpt_start
    lithium_residuals.extend(
        float(record["whole_cell_lithium_residual_mol"])
        for record in full_rpt["batch_records"]
    )
    strict_flux_residuals.extend(full_rpt["strict_flux_residuals_mol"])
    pore_residuals.extend(
        float(record["initial_conservation"]["raw_pore_volume_residual_m3"])
        for record in full_rpt["batch_records"]
    )
    conservation = strict_conservation_gates(
        lithium_residuals_mol=[*lithium_residuals, *strict_flux_residuals],
        pore_residuals_m3=pore_residuals,
    )
    all_gates = bool(
        selected["m1_pass"]
        and reload_passed
        and tail["standalone_tail_validation"]["status"] == "validated"
        and tail["conservation_gates"]["lithium_closure_passed"]
        and tail["conservation_gates"]["pore_exact_zero_passed"]
        and conservation["lithium_closure_passed"]
        and conservation["pore_exact_zero_passed"]
        and full_rpt.get("status") == "completed"
        and full_rpt.get("completed_step_count") == 144
        and full_rpt.get("completed_batch_count") == 38
    )
    summary = {
        "status": "completed" if full_rpt.get("status") == "completed" else str(full_rpt.get("status")),
        "task_id": "subtask-r2-track-a-physics-and-wave1b",
        "work_item": "1A-1",
        "cell_id": CELL_ID,
        "candidate_index": selected.get("candidate_index"),
        "rpt_cycle": RPT_CYCLE,
        "clean_tail": {key: value for key, value in tail.items() if not key.startswith("_")},
        "candidate_screening": {
            "prior_config": "configs/sbi_0p1c_prior.json",
            "seed": SEED_11D,
            "sampled_prior_draws": screen["prior_draw_count"],
            "completed_forward_count": screen["completed_attempt_count"],
            "m1_pass_count": screen["m1_pass_count"],
            "physical_regression_result": (
                None if physical_regression_result is None else dict(physical_regression_result)
            ),
            "selected_candidate": _candidate_public_record(selected),
            "attempts": candidates,
            "candidate_indexed_conservation_results": (
                _candidate_indexed_conservation_rows(candidates)
                + _candidate_indexed_conservation_rows(
                    [_candidate_public_record(independent_replay)],
                    run_role="independent_m1_replay",
                )
            ),
            "independent_m1_replay": _candidate_public_record(independent_replay),
            "small_real_dfn_sanity": screen["small_real_dfn_sanity"],
        },
        "reload_continuation": {
            "state_path": str(state_path),
            "reload_max_abs_native_state_difference": reload_difference,
            "reload_exact_native_state_passed": reload_passed,
        },
        "isothermal_10m": {
            "status": "completed" if len(m_cycle_records) == 10 else "failed",
            "protocol_code": "M",
            "counterfactual": True,
            "cycle_records": m_cycle_records,
            "runtime_sec_per_cycle": m_cycle_runtime_seconds,
            "median_runtime_sec_per_cycle": float(np.median(m_cycle_runtime_seconds)),
        },
        "full_144_step_rpt": {
            "rpt_cycle": 100,
            "status": full_rpt.get("status"),
            "completed_batch_count": full_rpt.get("completed_batch_count"),
            "completed_step_count": full_rpt.get("completed_step_count"),
            "full_rpt_protocol_complete": full_rpt.get("full_rpt_protocol_complete"),
            "scope": full_rpt["continuation_state_provenance"]["scope"],
            "batch_records": [
                {"candidate_index": selected.get("candidate_index"), **record}
                for record in full_rpt.get("batch_records", [])
            ],
            "preparation_prefix_reconstructed": False,
            "parameter_anchor_initial_liquid_inventory_ledger": full_rpt_ledger,
            "runtime_sec": full_rpt_elapsed,
            "failure_message": full_rpt.get("failure_message"),
            "failure_traceback": full_rpt.get("failure_traceback"),
        },
        "conservation_gates": conservation,
        "candidate_indexed_conservation_results": [{
            "candidate_index": selected.get("candidate_index"),
            "run_role": "selected_candidate_full_1a1_chain",
            "capacity_error_mah": float(selected["capacity_error_mah"]),
            "initial_state_conservation": tail["batch_records"][0]["initial_conservation"],
            "whole_cell_total_lithium_residuals_mol": [
                {
                    "run_id": f"tail_batch_{record['batch_index']}",
                    "residual_mol": record.get("whole_cell_lithium_residual_mol"),
                }
                for record in tail["batch_records"]
            ] + [
                {
                    "run_id": f"m_cycle_{record['cycle_number']}",
                    "residual_mol": record.get("whole_cell_lithium_residual_mol"),
                }
                for record in m_cycle_records
            ] + [
                {
                    "run_id": f"rpt_batch_{record['batch_index']}",
                    "residual_mol": record.get("whole_cell_lithium_residual_mol"),
                }
                for record in full_rpt.get("batch_records", [])
            ],
            "per_pool_flux_residuals_mol": [
                {
                    "run_id": f"tail_batch_{record['batch_index']}",
                    "residuals_mol": record.get(
                        "flux_consistent_lithium_closure", {}
                    ).get("per_pool_flux_residuals_mol"),
                }
                for record in tail["batch_records"]
            ] + [
                {
                    "run_id": f"m_cycle_{record['cycle_number']}",
                    "residuals_mol": record.get(
                        "flux_consistent_lithium_closure", {}
                    ).get("per_pool_flux_residuals_mol"),
                }
                for record in m_cycle_records
            ] + [
                {
                    "run_id": f"rpt_batch_{record['batch_index']}",
                    "residuals_mol": record.get(
                        "flux_consistent_lithium_closure", {}
                    ).get("per_pool_flux_residuals_mol"),
                }
                for record in full_rpt.get("batch_records", [])
            ],
            "raw_pore_volume_residuals_m3": [
                {
                    "run_id": f"tail_batch_{record['batch_index']}",
                    "residual_m3": record.get("initial_conservation", {}).get(
                        "raw_pore_volume_residual_m3"
                    ),
                }
                for record in tail["batch_records"]
            ] + [
                {
                    "run_id": f"m_cycle_{record['cycle_number']}",
                    "residual_m3": record.get("initial_conservation", {}).get(
                        "raw_pore_volume_residual_m3"
                    ),
                }
                for record in m_cycle_records
            ] + [
                {
                    "run_id": f"rpt_batch_{record['batch_index']}",
                    "residual_m3": record.get("initial_conservation", {}).get(
                        "raw_pore_volume_residual_m3"
                    ),
                }
                for record in full_rpt.get("batch_records", [])
            ],
        }],
        "strict_flux_residuals_mol": strict_flux_residuals,
        "strict_flux_residuals_by_candidate_index": {
            str(selected.get("candidate_index")): strict_flux_residuals
        },
        "physical_regression_result": (
            None if physical_regression_result is None else dict(physical_regression_result)
        ),
        "raw_pore_volume_residual_m3": conservation["raw_pore_volume_residuals_m3"],
        "raw_pore_volume_residuals_by_candidate_index": {
            str(selected.get("candidate_index")): conservation[
                "raw_pore_volume_residuals_m3"
            ]
        },
        "initial_liquid_inventory_ledger": tail["initial_liquid_inventory_ledger"],
        "m1_replay_error_mah": float(selected["capacity_error_mah"]),
        "quality_flags": dict(QUALITY_FLAGS),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "all_wave1a1_gates_passed": all_gates,
    }
    atomic_json(output / "1a1_summary.json", summary)
    return summary


def _restore_checkpoint_solution(
    *,
    output_dir: Path,
) -> tuple[dict[str, Any], Any, Any, Any]:
    summary_path = output_dir / "1a1_summary.json"
    metadata_path = output_dir / "cell8_rpt100_checkpoint.json"
    state_path = output_dir / "cell8_rpt100_isothermal_anchor.pkl"
    if not summary_path.is_file() or not metadata_path.is_file() or not state_path.is_file():
        raise FileNotFoundError("Wave 1A-1 did not publish its complete RPT100 checkpoint")
    summary = load_json_object(summary_path)
    metadata = load_json_object(metadata_path)
    if metadata.get("contract_digest") != CONTRACT_DIGEST or metadata.get("run_id") != RUN_ID:
        raise ValueError("RPT100 checkpoint does not match the frozen Issue #38 contract")
    if metadata.get("thermal_mode") != "isothermal" or metadata.get(
        "material_volume_porosity_candidate"
    ) is not True:
        raise ValueError("RPT100 source checkpoint is not the clean isothermal Ai2020 anchor")
    candidate = metadata.get("candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError("clean RPT100 checkpoint has no candidate provenance")
    if candidate.get("source_kind") not in {
        PURE_PRIOR_SOURCE_KIND,
        CONDITIONED_BRACKET_SOURCE_KIND,
        VERIFIED_CCCV_ANCHOR_SOURCE_KIND,
    }:
        raise ValueError("clean RPT100 checkpoint has unregistered 11D source provenance")
    if candidate.get("source_checkpoint") or candidate.get("posterior_sha256"):
        raise ValueError("clean RPT100 checkpoint reuses a prohibited state or posterior")
    if summary.get("clean_tail", {}).get("m1_gate", {}).get("m1_pass") is not True:
        raise ValueError("clean RPT100 checkpoint has no passing independent M1 replay")
    state = _load_solution_pickle(state_path)
    boundary, handoff = _restore_boundary(metadata)
    return summary, metadata, state, (boundary, handoff)


def _initial_map_residuals(audit: Mapping[str, Any], handoff) -> dict[str, Any]:
    solid_expected = asdict(handoff.target_solid_lithium)
    solid_actual = audit["solid_lithium_mol"]
    per_pool = {
        key: float(solid_actual[key]) - float(solid_expected[key])
        for key in solid_expected
    }
    liquid = float(audit["electrolyte_lithium_mol"]) - float(
        handoff.target_liquid_lithium_mol
    )
    pore = float(audit["accessible_pore_volume_m3"]) - float(
        handoff.target_pore_volume_m3
    )
    return {
        "per_pool_solid_lithium_residuals_mol": per_pool,
        "liquid_lithium_residual_mol": liquid,
        "raw_pore_volume_residual_m3": pore,
        "max_abs_lithium_residual_mol": max(
            [abs(liquid), *(abs(value) for value in per_pool.values())]
        ),
    }


def _electrolyte_multiplier_for_handoff(handoff) -> float:
    """Map source electrolyte concentration onto the target domain inventory."""
    multiplier = (
        float(handoff.target_liquid_lithium_mol)
        / float(handoff.source_liquid_lithium_mol)
        * float(handoff.source_fraction)
        / float(handoff.target_fraction)
    )
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("wetted-domain handoff produced an invalid electrolyte multiplier")
    return multiplier


def _build_thermal_cache_equivalence(
    *,
    candidate,
    p0_log10,
    solver_config,
    domain_config,
    handoff,
    source_solution,
    thermal_config,
) -> dict[str, Any]:
    from cccv_simulation.wetted_domain_forward import (
        _remap_solution_to_discretised_y0_with_thermal_state,
        evaluate_wetted_initial_state,
    )
    from cccv_simulation.step_runtime_cache import StepRuntimeCache

    cached_runner = _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=p0_log10,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=handoff,
        thermal_config=thermal_config,
        flux_diagnostic_accumulators=True,
    )
    cached_key = cached_runner.runtime_context_key()
    cached_initial_audit = evaluate_wetted_initial_state(
        cached_runner.model,
        cached_runner.parameter_values,
        cached_runner.solver,
        cached_runner.var_pts,
        fraction=handoff.target_fraction,
        runtime_cache=cached_runner.step_runtime_cache,
        runtime_context_key=cached_key,
        source_solution=source_solution,
        electrolyte_multiplier=1.0,
        allow_thermal_state_handoff=True,
    )
    cached_entry = cached_runner.step_runtime_cache.lookup_audit(cached_key)
    if cached_entry is None:
        raise RuntimeError("thermal audit runtime cache did not retain its built model")
    cached_vector, cached_map_audit = _remap_solution_to_discretised_y0_with_thermal_state(
        source_solution,
        cached_entry["model"],
        electrolyte_multiplier=1.0,
        inputs={"Joule MJ1 accessible electrode domain fraction": handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )

    fresh_runner = _make_rpt_runner(
        candidate=candidate,
        log10_7d_parameters=p0_log10,
        solver_config=solver_config,
        domain_config=domain_config,
        handoff=handoff,
        thermal_config=thermal_config,
        flux_diagnostic_accumulators=True,
    )
    fresh_runner.step_runtime_cache = StepRuntimeCache()
    fresh_key = fresh_runner.runtime_context_key()
    fresh_initial_audit = evaluate_wetted_initial_state(
        fresh_runner.model,
        fresh_runner.parameter_values,
        fresh_runner.solver,
        fresh_runner.var_pts,
        fraction=handoff.target_fraction,
        runtime_cache=fresh_runner.step_runtime_cache,
        runtime_context_key=fresh_key,
        source_solution=source_solution,
        electrolyte_multiplier=1.0,
        allow_thermal_state_handoff=True,
    )
    fresh_entry = fresh_runner.step_runtime_cache.lookup_audit(fresh_key)
    if fresh_entry is None:
        raise RuntimeError("fresh thermal build did not retain its audit model")
    fresh_vector, fresh_map_audit = _remap_solution_to_discretised_y0_with_thermal_state(
        source_solution,
        fresh_entry["model"],
        electrolyte_multiplier=1.0,
        inputs={"Joule MJ1 accessible electrode domain fraction": handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )
    if cached_vector.shape != fresh_vector.shape:
        raise ValueError("cached and fresh thermal state layouts differ")
    difference = float(np.max(np.abs(cached_vector - fresh_vector)))
    return {
        "cached_runtime_context_key": cached_key,
        "fresh_runtime_context_key": fresh_key,
        "same_physics_context_key": cached_key == fresh_key,
        "cached_audit": cached_initial_audit,
        "fresh_audit": fresh_initial_audit,
        "cached_thermal_state_mapping": cached_map_audit,
        "fresh_thermal_state_mapping": fresh_map_audit,
        "cached_fresh_max_abs_initial_state_difference": difference,
        "cached_fresh_initial_state_exactly_equal": bool(np.array_equal(cached_vector, fresh_vector)),
        "reuse_scope": "fresh cache build equivalence; runtime-cache reuse remains mandatory",
    }


def _thermal_cache_equivalence_passed(record: Mapping[str, Any]) -> bool:
    """Require exact cached/fresh mapping and the registered 25 C thermal state."""
    cached_temperature = record.get("cached_thermal_state_mapping", {}).get(
        "thermal_state", {}
    ).get("temperature_k")
    fresh_temperature = record.get("fresh_thermal_state_mapping", {}).get(
        "thermal_state", {}
    ).get("temperature_k")
    return bool(
        record.get("same_physics_context_key") is True
        and record.get("cached_fresh_initial_state_exactly_equal") is True
        and record.get("cached_fresh_max_abs_initial_state_difference") == 0.0
        and cached_temperature == REFERENCE_TEMPERATURE_K
        and fresh_temperature == REFERENCE_TEMPERATURE_K
    )


def _tightened_solver_rtol_preserving_registered_atol(
    solver_config: Mapping[str, Any],
) -> dict[str, Any]:
    """Tighten the scalar relative tolerance while preserving required base atol."""
    result = dict(solver_config)
    result["rtol"] = float(result["rtol"]) / 10.0
    return result


def _collect_p1_step_records(
    *,
    solution,
    cycle_number: int,
    thermal_config: Mapping[str, Any],
    accessible_fraction: float,
    parameter_values: Any,
    batch_index: int,
) -> list[dict[str, Any]]:
    cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
    steps = list(getattr(cycle, "steps", None) or [])
    if not steps:
        raise ValueError("accepted H/RPT solution does not expose stepwise solutions")
    gamma0 = float(parameter_values["Dead lithium decay constant [s-1]"])
    sei_reference = float(parameter_values["Initial SEI thickness [m]"])
    return [
        {
            "cycle_number": int(cycle_number),
            "batch_index": int(batch_index),
            "step_index": index,
            "step_description": str(getattr(step, "_step_name", None) or getattr(step, "termination", "step")),
            "protocol_phase": (
                "rest"
                if "rest" in str(
                    getattr(step, "_step_name", None)
                    or getattr(step, "termination", "step")
                ).lower()
                else "cv"
                if "cv" in str(
                    getattr(step, "_step_name", None)
                    or getattr(step, "termination", "step")
                ).lower()
                else "cc"
            ),
            **thermal_and_plating_step_diagnostics(
                step,
                thermal_config=thermal_config,
                accessible_fraction=accessible_fraction,
                dead_lithium_decay_constant_s=gamma0,
                sei_reference_thickness_m=sei_reference,
            ),
        }
        for index, step in enumerate(steps)
    ]


def _protocol_phase_for_control(control: Any) -> str:
    phases = {"CC": "cc", "CV": "cv", "REST": "rest"}
    try:
        return phases[str(control).upper()]
    except KeyError as exc:
        raise ValueError(f"unregistered thermal-convergence step control: {control!r}") from exc


def _collect_p1_cycle_step_records(
    *,
    solution,
    cycle_number: int,
    thermal_config: Mapping[str, Any],
    accessible_fraction: float,
    parameter_values: Any,
) -> list[dict[str, Any]]:
    """Collect H-cycle step diagnostics using the executed cycle identity."""
    return _collect_p1_step_records(
        solution=solution,
        cycle_number=cycle_number,
        thermal_config=thermal_config,
        accessible_fraction=accessible_fraction,
        parameter_values=parameter_values,
        batch_index=cycle_number,
    )


def compare_thermal_energy_convergence(
    coarse_records: Sequence[Mapping[str, Any]],
    fine_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compare paired coarse/fine RPT heat integrals using a quarter gate."""
    def key(record):
        return (int(record["batch_index"]), int(record["step_index"]))

    coarse = {key(record): record for record in coarse_records}
    fine = {key(record): record for record in fine_records}
    if not coarse or coarse.keys() != fine.keys():
        raise ValueError("coarse and fine thermal runs must contain the same RPT steps")
    phase_counts: dict[str, int] = {}
    pairs = []
    for identity in sorted(coarse):
        left, right = coarse[identity], fine[identity]
        threshold = float(left["heat_balance_threshold_j"])
        limit = 0.25 * threshold
        heat_difference = abs(
            float(left["integrated_heat_plus_cooling_j"])
            - float(right["integrated_heat_plus_cooling_j"])
        )
        energy_difference = abs(
            float(left["stored_energy_change_j"])
            - float(right["stored_energy_change_j"])
        )
        phase = str(left.get("protocol_phase", "unknown"))
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        pairs.append({
            "batch_index": identity[0],
            "step_index": identity[1],
            "protocol_phase": phase,
            "quarter_threshold_j": limit,
            "integrated_heat_abs_difference_j": heat_difference,
            "stored_energy_abs_difference_j": energy_difference,
            "both_differences_below_quarter_threshold": bool(
                heat_difference < limit and energy_difference < limit
            ),
            "fine_heat_balance_passed": bool(right["heat_balance_passed"]),
        })
    required_phases = {"cc", "cv", "rest"}
    phase_coverage = required_phases <= set(phase_counts)
    passed = phase_coverage and all(
        pair["both_differences_below_quarter_threshold"]
        and pair["fine_heat_balance_passed"]
        for pair in pairs
    )
    return {
        "method": (
            "registered_RPT100_0p1c_discharge_anchor_then_0p5c_mode; "
            "stepwise_fine_run_with_half_max_step_duration_and_10x_tighter_rtol"
        ),
        "coarse_step_count": len(coarse),
        "fine_step_count": len(fine),
        "phase_counts": phase_counts,
        "required_cc_cv_rest_phases_present": phase_coverage,
        "max_integrated_heat_difference_j": max(
            pair["integrated_heat_abs_difference_j"] for pair in pairs
        ),
        "max_stored_energy_difference_j": max(
            pair["stored_energy_abs_difference_j"] for pair in pairs
        ),
        "per_step_comparisons": pairs,
        "fine_solution_closes_each_step": all(
            pair["fine_heat_balance_passed"] for pair in pairs
        ),
        "coarse_fine_differences_below_quarter_threshold": all(
            pair["both_differences_below_quarter_threshold"] for pair in pairs
        ),
        "thermal_energy_convergence_passed": passed,
    }


def _thermal_candidate_metrics(p0_log10: Sequence[float], p1_log10: Sequence[float]) -> dict[str, Any]:
    factors = {
        name: arrhenius_factor(REFERENCE_TEMPERATURE_K, energy)
        for name, energy in ACTIVATION_ENERGIES_J_MOL.items()
    }
    return {
        "p0_log10": [float(value) for value in p0_log10],
        "p1_log10": [float(value) for value in p1_log10],
        "p1_changed_axes": np.flatnonzero(
            np.asarray(p1_log10, dtype=np.float64) != np.asarray(p0_log10, dtype=np.float64)
        ).astype(int).tolist(),
        "p1_changed_axis_name": P1_AXIS_NAME,
        "arrhenius_factors_at_298p15_k": factors,
        "arrhenius_reference_max_abs_difference_from_unity": max(
            abs(value - 1.0) for value in factors.values()
        ),
        "built_in_temperature_dependencies_retained": [
            "RT/F in Butler-Volmer and reversible plating kinetics",
            "PyBaMM SEI and plating submodel temperature terms",
        ],
        "ocp_entropic_heat": "zero from existing MJ1 OCP entropic coefficients",
    }


def _compare_thermal_discharge_curves(
    *,
    isothermal_q_ah: Sequence[float],
    isothermal_voltage_v: Sequence[float],
    thermal_curves: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure whether increasing heat transfer converges to the iso DFN result."""
    q_iso = np.asarray(isothermal_q_ah, dtype=np.float64).reshape(-1)
    v_iso = np.asarray(isothermal_voltage_v, dtype=np.float64).reshape(-1)
    if (
        q_iso.size < 2
        or q_iso.shape != v_iso.shape
        or not np.isfinite(q_iso).all()
        or not np.isfinite(v_iso).all()
        or np.any(np.diff(q_iso) < 0)
    ):
        raise ValueError("isothermal discharge curve must be a finite increasing Q-V trace")
    if not thermal_curves:
        raise ValueError("numerical isothermal-limit check requires thermal discharge curves")
    q_iso = q_iso - q_iso[0]
    q_iso_end = float(q_iso[-1])
    grid = np.linspace(0.0, q_iso_end, 1000)
    v_iso_grid = np.interp(grid, q_iso, v_iso)
    records = []
    prior = None
    for curve in sorted(
        thermal_curves,
        key=lambda item: float(item["heat_transfer_coefficient_w_m2_k"]),
    ):
        h = float(curve["heat_transfer_coefficient_w_m2_k"])
        q = np.asarray(curve["q_ah"], dtype=np.float64).reshape(-1)
        v = np.asarray(curve["voltage_v"], dtype=np.float64).reshape(-1)
        temperature = np.asarray(curve["temperature_k"], dtype=np.float64).reshape(-1)
        if (
            not math.isfinite(h)
            or h <= 0
            or q.size < 2
            or q.shape != v.shape
            or not np.isfinite(q).all()
            or not np.isfinite(v).all()
            or not temperature.size
            or not np.isfinite(temperature).all()
            or np.any(np.diff(q) < 0)
        ):
            raise ValueError("thermal discharge curve or temperature trace is invalid")
        q = q - q[0]
        common_end = min(q_iso_end, float(q[-1]))
        common_grid = grid[grid <= common_end]
        if common_grid.size < 2:
            raise ValueError("isothermal and thermal curves have no common discharge capacity range")
        iso_v = np.interp(common_grid, q_iso, v_iso)
        thermal_v = np.interp(common_grid, q, v)
        qv_rmse = float(np.sqrt(np.mean((thermal_v - iso_v) ** 2)))
        capacity_difference_mah = abs(float(q[-1]) - q_iso_end) * 1000.0
        temperature_difference_k = float(np.max(np.abs(temperature - REFERENCE_TEMPERATURE_K)))
        metrics = {
            "heat_transfer_coefficient_w_m2_k": h,
            "thermal_cutoff_capacity_ah": float(q[-1]),
            "isothermal_cutoff_capacity_ah": q_iso_end,
            "cutoff_capacity_abs_difference_mah": capacity_difference_mah,
            "full_qv_rmse_v": qv_rmse,
            "max_abs_temperature_difference_from_298p15_k": temperature_difference_k,
            "temperature_min_k": float(np.min(temperature)),
            "temperature_max_k": float(np.max(temperature)),
        }
        if prior is not None:
            metrics["capacity_difference_nonincreasing"] = bool(
                capacity_difference_mah <= prior["cutoff_capacity_abs_difference_mah"] + 1e-9
            )
            metrics["qv_rmse_nonincreasing"] = bool(qv_rmse <= prior["full_qv_rmse_v"] + 1e-12)
            metrics["temperature_difference_nonincreasing"] = bool(
                temperature_difference_k
                <= prior["max_abs_temperature_difference_from_298p15_k"] + 1e-12
            )
        records.append(metrics)
        prior = metrics
    passed = all(
        record.get(key, True)
        for record in records
        for key in (
            "capacity_difference_nonincreasing",
            "qv_rmse_nonincreasing",
            "temperature_difference_nonincreasing",
        )
    ) and records[-1]["cutoff_capacity_abs_difference_mah"] < 5.0
    return {
        "method": "real_same_initial_state_0p1c_DFN_discharge_with_increasing_h",
        "isothermal_solution_temperature_k": REFERENCE_TEMPERATURE_K,
        "thermal_solutions": records,
        "temperature_qv_and_cutoff_capacity_converge_stepwise": passed,
        "highest_h_cutoff_capacity_abs_difference_lt_5_mAh": bool(
            records[-1]["cutoff_capacity_abs_difference_mah"] < 5.0
        ),
        "analytical_arrhenius_unity_is_not_used_as_the_physical_gate": True,
    }


def _run_numerical_isothermal_limit(
    *,
    candidate,
    p0_log10: Sequence[float],
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    """Run matched isothermal and increasing-h 0.1C DFN discharges."""
    from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps

    def run_one(thermal_config):
        runner = _initial_placeholder_runner(
            candidate=candidate,
            p0_log10=p0_log10,
            solver_config=solver_config,
            domain_config=domain_config,
            reservoir_state=candidate.reservoir_state,
            thermal_config=thermal_config,
        )
        boundary, handoff, lam_increment, _ledger = _initial_boundary_and_handoff(
            runner, candidate.reservoir_state.__dict__
        )
        _plan, coupled = _run_anchor_discharge(
            runner=runner,
            candidate=candidate,
            reference=reference,
            boundary=boundary,
            handoff=handoff,
            mechanical_lam_increment_mol=lam_increment,
            ec_partial_molar_volume_m3_mol=float(
                domain_config["ec_partial_molar_volume_m3_mol"]
            ),
        )
        if coupled.get("status") != "completed":
            raise RuntimeError(
                f"isothermal-limit 0.1C discharge failed: {coupled.get('status')} "
                f"{coupled.get('failure_message', '')}"
            )
        q, voltage, _ = concatenate_cc_cv_discharge_steps(
            coupled["forward"]["step_results"]
        )
        solution = coupled["forward"]["continuation_solution"]
        cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
        temperature = []
        if thermal_config is not None:
            for step in list(getattr(cycle, "steps", None) or []):
                temperature.extend(
                    _solution_series(step, TEMPERATURE_VARIABLE).tolist()
                )
        else:
            temperature = [REFERENCE_TEMPERATURE_K]
        return {
            "q_ah": np.asarray(q, dtype=np.float64).reshape(-1),
            "voltage_v": np.asarray(voltage, dtype=np.float64).reshape(-1),
            "temperature_k": np.asarray(temperature, dtype=np.float64).reshape(-1),
            "whole_cell_lithium_residual_mol": float(
                coupled["whole_cell_lithium_balance_residual_mol"]
            ),
            "raw_pore_volume_residual_m3": float(
                _batch_initial_conservation(coupled, handoff)["raw_pore_volume_residual_m3"]
            ),
            "runner": runner,
        }

    isothermal = run_one(None)
    h_values = (
        HEAT_TRANSFER_COEFFICIENT_W_M2_K,
        HEAT_TRANSFER_COEFFICIENT_W_M2_K * 10.0,
        HEAT_TRANSFER_COEFFICIENT_W_M2_K * 100.0,
        HEAT_TRANSFER_COEFFICIENT_W_M2_K * 1000.0,
    )
    thermal_results = []
    for h_value in h_values:
        config = lumped_thermal_config(heat_transfer_coefficient_w_m2_k=h_value)
        result = run_one(config)
        thermal_results.append({
            "heat_transfer_coefficient_w_m2_k": h_value,
            "q_ah": result["q_ah"],
            "voltage_v": result["voltage_v"],
            "temperature_k": result["temperature_k"],
            "whole_cell_lithium_residual_mol": result[
                "whole_cell_lithium_residual_mol"
            ],
            "raw_pore_volume_residual_m3": result["raw_pore_volume_residual_m3"],
        })
    comparison = _compare_thermal_discharge_curves(
        isothermal_q_ah=isothermal["q_ah"],
        isothermal_voltage_v=isothermal["voltage_v"],
        thermal_curves=thermal_results,
    )
    comparison["isothermal_cutoff_capacity_ah"] = float(
        isothermal["q_ah"][-1] - isothermal["q_ah"][0]
    )
    comparison["isothermal_whole_cell_lithium_residual_mol"] = isothermal[
        "whole_cell_lithium_residual_mol"
    ]
    comparison["isothermal_raw_pore_volume_residual_m3"] = isothermal[
        "raw_pore_volume_residual_m3"
    ]
    comparison["raw_isothermal_curve"] = {
        "q_ah": isothermal["q_ah"].tolist(),
        "voltage_v": isothermal["voltage_v"].tolist(),
    }
    comparison["raw_thermal_curves"] = [
        {
            key: (_json_value(value) if key not in {"q_ah", "voltage_v", "temperature_k"}
                  else np.asarray(value, dtype=np.float64).tolist())
            for key, value in item.items()
        }
        for item in thermal_results
    ]
    return comparison


def _load_verified_cccv_anchor(path: str | Path) -> dict[str, Any]:
    anchor_path = Path(path).expanduser().resolve(strict=True)
    payload = load_json_object(anchor_path)
    records = [payload]
    for key in (
        "anchor", "candidate", "selected_candidate", "verified_anchor",
        "source_anchor", "verified_parameters", "actual_cccv_independent_replay",
    ):
        value = payload.get(key)
        if isinstance(value, Mapping):
            records.append(value)
    coordinate_names = (
        "sampling_coordinates_11d",
        "coordinates_11d",
        "eleven_d_coordinates",
        "eleven_d_parameter_coordinates",
        "parameter_coordinates_11d",
        "coordinate_11d",
    )
    coordinates = next(
        (
            record[name]
            for record in records
            for name in coordinate_names
            if name in record
        ),
        None,
    )
    coords = np.asarray(coordinates, dtype=np.float64) if coordinates is not None else None
    if coords is None or coords.shape != (11,) or not np.isfinite(coords).all():
        raise ValueError("verified anchor JSON must provide eleven finite 11D coordinates")
    physical_values = payload.get("physical_parameters_11d")
    physical = None
    if physical_values is not None:
        physical = np.asarray(physical_values, dtype=np.float64)
        if physical.shape != (11,) or not np.isfinite(physical).all():
            raise ValueError("verified anchor physical_parameters_11d must contain eleven finite values")
    names = payload.get("parameter_names_11d")
    if names is not None and (
        not isinstance(names, list)
        or len(names) != 11
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("verified anchor parameter_names_11d must identify eleven ordered parameters")

    cell_values = [record.get("cell_id", record.get("cell")) for record in records]
    if not any(value in (8, "8", "cell_8") for value in cell_values):
        raise ValueError("verified anchor JSON must identify cell_8")
    cycle_values = [record.get("rpt_cycle", record.get("cycle")) for record in records]
    if not any(value in (100, "100", "RPT100", "rpt100") for value in cycle_values):
        raise ValueError("verified anchor JSON must identify RPT100")

    evidence = []
    if any(key in payload for key in ("m1_pass", "m1_error_mah", "e0_mAh")):
        evidence.append(payload)
    for record in records:
        for key in (
            "m1_gate", "m1_verification", "m1_validation", "actual_cccv_validation",
            "m1_actual_cccv", "actual_cccv_independent_replay", "verification",
            "validation", "validation_evidence",
        ):
            value = record.get(key)
            if isinstance(value, Mapping):
                evidence.append(value)
    for record in evidence:
        status = str(record.get("status", "")).lower()
        passed = (
            record.get("m1_pass") is True
            or record.get("m1_passed") is True
            or record.get("passed") is True
            or record.get("pass") is True
            or status in {"passed", "verified", "completed"}
        )
        error = next(
            (
                float(record[key])
                for key in (
                    "e0_mAh", "e0_mah", "capacity_error_mah", "m1_error_mah",
                    "error_mah", "error_mAh", "m1_replay_error_mAh",
                )
                if key in record and record[key] is not None
            ),
            None,
        )
        metrics = record.get("metrics")
        if error is None and isinstance(metrics, Mapping):
            metric_error = metrics.get("capacity_error_mAh")
            if metric_error is not None:
                error = float(metric_error)
        method = " ".join(
            str(scope.get(key, ""))
            for scope in (*records, record)
            for key in (
                    "method", "protocol", "stage", "verification_method",
                    "validation_method", "source", "verification_protocol",
            )
        ).lower()
        if passed and error is not None and math.isfinite(error) and abs(error) < 5.0 and "cccv" in method:
            return {
                "path": str(anchor_path),
                "payload": payload,
                "coordinates_11d": coords.tolist(),
                "physical_parameters_11d": None if physical is None else physical.tolist(),
                "parameter_names_11d": names,
                "m1_error_mah": float(error),
                "m1_evidence": dict(record),
            }
    raise ValueError(
        "verified anchor JSON lacks a passing actual CCCV M1 record with abs(error) < 5 mAh"
    )


def _build_verified_anchor_tail(
    *,
    data_root: str | Path,
    output_dir: Path,
    anchor_json: str | Path,
) -> dict[str, Any]:
    """Replay M1 and finish the 74-step RPT100 tail from Worker B's verified anchor."""
    from identification_7d.prior import load_li2025_7d_prior

    anchor = _load_verified_cccv_anchor(anchor_json)
    occupied = (
        output_dir / "1a1_summary.json",
        output_dir / "cell8_rpt100_checkpoint.json",
        output_dir / "cell8_rpt100_isothermal_anchor.pkl",
    )
    if any(path.exists() for path in occupied):
        raise FileExistsError(
            "refusing to mix a verified Worker B anchor with an existing RPT100 checkpoint"
        )
    root = Path(__file__).resolve().parents[2]
    sim_cfg, base_cfg, domain_cfg, prior_cfg = _load_runtime_configs(root)
    observed_qv, observed_path = load_cell8_rpt100_qv(data_root)
    reference = load_cell8_fresh_reference(data_root)
    p0_specs = load_li2025_7d_prior(
        root / "configs/internal/joule_mj1_7d_prior_margins.json"
    )
    p0 = tuple(float(spec.mode) for spec in p0_specs)
    valid, domain_report = _domain_validity(anchor["coordinates_11d"], prior_cfg)
    if not valid:
        raise ValueError("verified anchor coordinates fail the registered 11D geometry/OCV domain")
    candidate_result = _screen_one_candidate(
        index=0,
        coordinates=anchor["coordinates_11d"],
        prior_config=prior_cfg,
        mechanism_config=base_cfg,
        p0_log10=p0,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reference=reference,
        observed_qv=observed_qv,
        source_kind=PURE_PRIOR_SOURCE_KIND,
    )
    candidate_result["candidate_provenance"] = {
        **candidate_result.get("candidate_provenance", {}),
        "source_kind": VERIFIED_CCCV_ANCHOR_SOURCE_KIND,
        "proposal_role": "verified_worker_b_actual_cccv_m1_anchor",
        "source_anchor_json": anchor["path"],
        "source_m1_error_mah": anchor["m1_error_mah"],
        "source_m1_evidence": anchor["m1_evidence"],
        "source_physical_parameters_11d": anchor.get("physical_parameters_11d"),
        "source_parameter_names_11d": anchor.get("parameter_names_11d"),
        "theta_n_source": "verified_worker_b_anchor_json",
        "theta_p_source": "verified_worker_b_anchor_json",
        "prior_seed": None,
        "prior_candidate_index": None,
        "source_checkpoint": None,
        "posterior_sha256": None,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    source_physical = anchor.get("physical_parameters_11d")
    replay_physical = candidate_result.get("physical_parameters_11d")
    if source_physical is not None and replay_physical is not None:
        if not np.allclose(
            np.asarray(source_physical, dtype=np.float64),
            np.asarray(replay_physical, dtype=np.float64),
            rtol=1e-10,
            atol=0.0,
        ):
            raise ValueError(
                "verified anchor physical_parameters_11d do not decode from its sampling_coordinates_11d"
            )
    candidate_gate = candidate_result.get("hard_conservation_gate")
    if (
        candidate_result.get("status") != "completed"
        or candidate_result.get("m1_pass") is not True
        or not isinstance(candidate_gate, Mapping)
        or candidate_gate.get("passed") is not True
    ):
        raise RuntimeError(
            "independent RPT100 M1 replay rejected the verified anchor: "
            f"status={candidate_result.get('status')}, "
            f"gate={candidate_gate}, "
            f"capacity_error_mah={candidate_result.get('capacity_error_mah')}"
        )
    tail = _run_clean_rpt100_tail(
        candidate_result,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
    )
    tail["candidate_provenance"] = dict(candidate_result["candidate_provenance"])
    checkpoint = tail.pop("_checkpoint")
    state_path = _atomic_solution_pickle(
        output_dir / "cell8_rpt100_isothermal_anchor.pkl",
        checkpoint["solution"],
    )
    reloaded = _load_solution_pickle(state_path)
    original_y = np.asarray(checkpoint["solution"].last_state.y, dtype=np.float64)
    reloaded_y = np.asarray(reloaded.last_state.y, dtype=np.float64)
    reload_difference = float(np.max(np.abs(original_y - reloaded_y)))
    reload_passed = bool(np.array_equal(original_y, reloaded_y))
    metadata = _tail_checkpoint_payload(tail, checkpoint=checkpoint)
    metadata.update({
        "state_path": str(state_path),
        "reload_max_abs_native_state_difference": reload_difference,
        "reload_exact_native_state_passed": reload_passed,
        "anchor_source_json": anchor["path"],
        "anchor_source_m1_error_mah": anchor["m1_error_mah"],
    })
    atomic_json(output_dir / "cell8_rpt100_checkpoint.json", metadata)
    tail["_checkpoint"] = checkpoint
    ready = bool(
        reload_passed
        and tail.get("m1_gate", {}).get("m1_pass") is True
        and tail.get("standalone_tail_validation", {}).get("status") == "validated"
        and tail.get("conservation_gates", {}).get("lithium_closure_passed") is True
        and tail.get("conservation_gates", {}).get("pore_exact_zero_passed") is True
    )
    summary = {
        "status": "verified_anchor_tail_ready" if ready else "anchor_tail_gate_failed",
        "task_id": "subtask-r2-track-a-physics-and-wave1b",
        "work_item": "verified_anchor_rpt100_tail",
        "cell_id": CELL_ID,
        "rpt_cycle": RPT_CYCLE,
        "anchor_source": {
            "json_path": anchor["path"],
            "source_m1_error_mah": anchor["m1_error_mah"],
            "source_m1_evidence": anchor["m1_evidence"],
            "sampling_coordinates_11d": anchor["coordinates_11d"],
            "domain_diagnostics": _json_value(domain_report),
        },
        "independent_m1_replay": _candidate_public_record(candidate_result),
        "candidate_indexed_conservation_results": _candidate_indexed_conservation_rows(
            [_candidate_public_record(candidate_result)],
            run_role="verified_anchor_independent_m1_replay",
        ),
        "clean_tail": {key: value for key, value in tail.items() if not key.startswith("_")},
        "reload_continuation": {
            "state_path": str(state_path),
            "reload_max_abs_native_state_difference": reload_difference,
            "reload_exact_native_state_passed": reload_passed,
        },
        "verified_anchor_tail_ready": ready,
        "all_wave1a1_gates_passed": False,
        "m1_replay_error_mah": candidate_result["capacity_error_mah"],
        "quality_flags": dict(QUALITY_FLAGS),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    atomic_json(output_dir / "1a1_summary.json", summary)
    return summary


def run_flux_convergence_probe(*, output_dir: str | Path) -> dict[str, Any]:
    """Run a short physical 1C event across output-density and solver-tolerance axes."""
    from identification_11d.sbi_0p1c_prior import sample_prior
    from identification_7d.prior import load_li2025_7d_prior

    root = Path(__file__).resolve().parents[2]
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "convergence_probe_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite the Issue38 convergence probe: {summary_path}")
    sim_cfg, base_cfg, domain_cfg, prior_cfg = _load_runtime_configs(root)
    coordinates, sample_report = sample_prior(prior_cfg, 1, seed=SEED_11D)
    coordinates = np.asarray(coordinates[0], dtype=np.float64)
    valid, domain_report = _domain_validity(coordinates, prior_cfg)
    if not valid:
        raise ValueError("fixed diagnostic-only prior proposal fails the 11D geometry/OCV domain")
    p0_specs = load_li2025_7d_prior(
        root / "configs/internal/joule_mj1_7d_prior_margins.json"
    )
    p0 = tuple(float(spec.mode) for spec in p0_specs)
    candidate, _physical, _mechanism, reservoir = _candidate_parameter_bundle(
        coordinates=coordinates,
        prior_config=prior_cfg,
        mech_config=base_cfg,
        p0_log10=p0,
    )
    p1_log10 = p1_plating_perturbation(p0, prior_specs=p0_specs)
    p1_candidate, _p1_physical, _p1_mechanism, p1_reservoir = (
        _candidate_parameter_bundle(
            coordinates=coordinates,
            prior_config=prior_cfg,
            mech_config=base_cfg,
            p0_log10=p1_log10,
        )
    )
    thermal = lumped_thermal_config()

    # Exercise the actual isothermal-to-lumped state initializer with a solved
    # same-candidate source, then audit its thermal RHS and model flux states.
    from cccv_simulation.wetted_domain_forward import (
        WettedDomainHandoff,
        extract_wetted_solid_lithium,
    )
    from cccv_simulation.dryout_observables import extract_joule_mj1_dryout_observables

    diagnostic_event = {
        "phase": "issue38_short_1c_diagnostic_discharge",
        "control": "CC",
        "direction": "discharge",
        "c_rate": 1.0,
        "termination_kind": "duration",
        "duration_s": 20.0,
    }
    isothermal_runner = _initial_placeholder_runner(
        candidate=candidate,
        p0_log10=p0,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=reservoir,
        output_period_s=2.0,
    )
    _iso_boundary, _iso_handoff, _iso_lam, _iso_ledger = _initial_boundary_and_handoff(
        isothermal_runner, reservoir.__dict__
    )
    isothermal_runner._parameter_anchor_active = True
    try:
        isothermal_source = isothermal_runner._run(
            key="issue38_thermal_handoff_source",
            phase="issue38_short_isothermal_source",
            cycle_number=RPT_CYCLE,
            protocol_code="H",
            specs=[diagnostic_event],
            starting_solution=None,
            starting_state_provenance={
                "cell_id": CELL_ID,
                "rpt_cycle": RPT_CYCLE,
                "state_kind": "diagnostic_parameter_anchor",
                "source_matched": False,
            },
            completion_provenance={
                "cell_id": CELL_ID,
                "rpt_cycle": RPT_CYCLE,
                "completed_cycle": RPT_CYCLE,
                "completed_event": "issue38_short_isothermal_source_complete",
                "state_kind": "pybamm_solution",
                "full_rpt_protocol_complete": False,
                "material_volume_porosity_candidate": True,
                "source_matched": False,
                "diagnostic_only": True,
            },
        )
    finally:
        isothermal_runner.__dict__.pop("_parameter_anchor_active", None)
    if isothermal_source.get("status") != "completed":
        raise RuntimeError(
            "short isothermal source solve failed before thermal continuation: "
            f"{isothermal_source.get('failure_message', isothermal_source.get('status'))}"
        )
    isothermal_solution = isothermal_source["continuation_solution"]
    source_inventory = extract_wetted_solid_lithium(
        isothermal_solution,
        lithium_per_sei_mole=float(
            isothermal_runner.parameter_values["Ratio of lithium moles to SEI moles"]
        ),
    )
    source_liquid = _solution_endpoint_value(
        isothermal_solution, "Total lithium in electrolyte [mol]", -1
    )
    source_dryout = extract_joule_mj1_dryout_observables(isothermal_solution)
    source_pore = float(source_dryout["pore_volume_m3"][1])
    thermal_source_handoff = WettedDomainHandoff(
        source_fraction=1.0,
        target_fraction=1.0,
        source_liquid_lithium_mol=source_liquid,
        target_liquid_lithium_mol=source_liquid,
        target_pore_volume_m3=source_pore,
        target_solid_lithium=source_inventory,
    )
    thermal_continuation_runner = _initial_placeholder_runner(
        candidate=candidate,
        p0_log10=p0,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=reservoir,
        thermal_config=thermal,
        output_period_s=2.0,
        flux_diagnostic_accumulators=True,
    )
    thermal_continuation_runner.handoff = thermal_source_handoff
    thermal_source_provenance = dict(
        isothermal_source.get("continuation_state_provenance", {})
    )
    thermal_source_provenance.update({
        "cell_id": CELL_ID,
        "rpt_cycle": RPT_CYCLE,
        "completed_cycle": RPT_CYCLE,
        "completed_event": "issue38_short_isothermal_source_complete",
        "state_kind": "pybamm_solution",
        "material_volume_porosity_candidate": True,
        "source_matched": False,
    })
    thermal_continuation = thermal_continuation_runner._run(
        key="issue38_thermal_continuation_probe",
        phase="issue38_short_thermal_continuation",
        cycle_number=RPT_CYCLE,
        protocol_code="H",
        specs=[{**diagnostic_event, "phase": "issue38_short_thermal_continuation", "duration_s": 10.0}],
        starting_solution=isothermal_solution,
        starting_state_provenance=thermal_source_provenance,
        completion_provenance={
            "cell_id": CELL_ID,
            "rpt_cycle": RPT_CYCLE,
            "completed_cycle": RPT_CYCLE,
            "completed_event": "issue38_short_thermal_continuation_complete",
            "state_kind": "pybamm_solution",
            "full_rpt_protocol_complete": False,
            "material_volume_porosity_candidate": True,
            "source_matched": False,
            "diagnostic_only": True,
        },
    )
    if thermal_continuation.get("status") != "completed":
        raise RuntimeError(
            "short thermal continuation failed: "
            f"{thermal_continuation.get('failure_message', thermal_continuation.get('status'))}"
        )
    thermal_continuation_solution = thermal_continuation["continuation_solution"]
    thermal_continuation_flux = _issue38_short_trajectory_flux_audit(
        solution=thermal_continuation_solution,
        initial_state_audit=thermal_continuation["initial_state_audit"],
        parameter_values=thermal_continuation_runner.parameter_values,
    )
    thermal_continuation_heat = thermal_and_plating_step_diagnostics(
        thermal_continuation_solution,
        thermal_config=thermal,
        accessible_fraction=1.0,
        dead_lithium_decay_constant_s=float(
            thermal_continuation_runner.parameter_values[
                "Dead lithium decay constant [s-1]"
            ]
        ),
        sei_reference_thickness_m=float(
            thermal_continuation_runner.parameter_values["Initial SEI thickness [m]"]
        ),
    )
    thermal_initial_residuals = {
        **thermal_continuation.get("initial_solid_alignment_residual_mol", {}),
        "electrolyte_mol": float(
            thermal_continuation.get("initial_liquid_alignment_residual_mol", math.nan)
        ),
    }
    thermal_initial_pore_residual = float(
        thermal_continuation.get("initial_pore_alignment_residual_m3", math.nan)
    )
    thermal_continuation_gate = bool(
        thermal_continuation_flux["independent_whole_cell_total_lithium_passed"]
        and all(
            math.isfinite(value) and abs(value) < LI_CLOSURE_LIMIT_MOL
            for value in thermal_initial_residuals.values()
        )
        and thermal_initial_pore_residual == 0.0
        and thermal_continuation_flux["all_pool_diagnostics_passed"]
        and thermal_continuation_heat["heat_balance_passed"]
    )
    thermal_continuation_record = {
        "status": thermal_continuation.get("status"),
        "source_status": isothermal_source.get("status"),
        "source_native_state_kind": isothermal_source.get(
            "continuation_state_provenance", {}
        ).get("state_kind"),
        "thermal_state_mapping": thermal_continuation.get(
            "domain_initialisation", {}
        ).get("thermal_state_transition"),
        "thermal_state_handoff_audit": thermal_continuation.get(
            "thermal_state_handoff_audit"
        ),
        "initial_state_lithium_residuals_mol": thermal_initial_residuals,
        "raw_initial_pore_volume_residual_m3": thermal_initial_pore_residual,
        "flux_convergence_audit": thermal_continuation_flux,
        "heat_balance": thermal_continuation_heat,
        "hard_conservation_passed": thermal_continuation_gate,
    }
    if not thermal_continuation_gate:
        raise RuntimeError(
            "short isothermal-to-lumped continuation failed hard/diagnostic gates: "
            f"{thermal_continuation_record}"
        )

    thermal_cache_equivalence = {
        "P0": _build_thermal_cache_equivalence(
            candidate=candidate,
            p0_log10=p0,
            solver_config=sim_cfg["solver"],
            domain_config=domain_cfg,
            handoff=thermal_source_handoff,
            source_solution=isothermal_solution,
            thermal_config=thermal,
        ),
        "P1": _build_thermal_cache_equivalence(
            candidate=p1_candidate,
            p0_log10=p1_log10,
            solver_config=sim_cfg["solver"],
            domain_config=domain_cfg,
            handoff=thermal_source_handoff,
            source_solution=isothermal_solution,
            thermal_config=thermal,
        ),
    }
    thermal_cache_contexts_distinct = (
        thermal_cache_equivalence["P0"]["cached_runtime_context_key"]
        != thermal_cache_equivalence["P1"]["cached_runtime_context_key"]
    )
    thermal_cache_compatibility_passed = bool(
        all(
            _thermal_cache_equivalence_passed(record)
            for record in thermal_cache_equivalence.values()
        )
        and thermal_cache_contexts_distinct
    )

    p1_runner = _initial_placeholder_runner(
        candidate=p1_candidate,
        p0_log10=p1_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=p1_reservoir,
        thermal_config=thermal,
        output_period_s=2.0,
        flux_diagnostic_accumulators=True,
    )
    p1_runner.handoff = thermal_source_handoff
    p1_event = {
        **diagnostic_event,
        "phase": "issue38_short_p1_1c_diagnostic_batch",
    }
    p1_forward = p1_runner._run(
        key="issue38_short_p1_batch_diagnostic",
        phase="issue38_short_p1_cycle_step_diagnostic",
        cycle_number=RPT_CYCLE + 1,
        protocol_code="H",
        specs=[p1_event],
        starting_solution=isothermal_solution,
        starting_state_provenance=thermal_source_provenance,
        completion_provenance={
            "cell_id": CELL_ID,
            "rpt_cycle": RPT_CYCLE,
            "completed_cycle": RPT_CYCLE + 1,
            "completed_event": "issue38_short_p1_single_batch_complete",
            "state_kind": "pybamm_solution",
            "protocol_code": "H",
            "full_rpt_protocol_complete": False,
            "source_matched": False,
            "material_volume_porosity_candidate": True,
            "diagnostic_only": True,
            "scope": "one_short_batch_step_not_a_complete_H_cycle",
        },
    )
    p1_short_batch_record = {
        "status": p1_forward.get("status"),
        "cycle_number": RPT_CYCLE + 1,
        "cycle_complete": False,
        "scope": "one real P1 lumped-temperature 1C batch step; not a full H cycle",
        "p0_log10": list(p0),
        "p1_log10": list(p1_log10),
        "changed_axes": np.flatnonzero(
            np.asarray(p1_log10, dtype=np.float64) != np.asarray(p0, dtype=np.float64)
        ).astype(int).tolist(),
        "event": p1_event,
        "thermal_rhs_audit_passed": False,
        "step_diagnostics": [],
        "hard_conservation_passed": False,
        "flux_convergence_audit": None,
        "heat_balance": None,
    }
    p1_short_batch_passed = False
    if p1_forward.get("status") == "completed":
        p1_solution = p1_forward["continuation_solution"]
        p1_flux_audit = _issue38_short_trajectory_flux_audit(
            solution=p1_solution,
            initial_state_audit=p1_forward["initial_state_audit"],
            parameter_values=p1_runner.parameter_values,
        )
        p1_heat = thermal_and_plating_step_diagnostics(
            p1_solution,
            thermal_config=thermal,
            accessible_fraction=thermal_source_handoff.target_fraction,
            dead_lithium_decay_constant_s=float(
                p1_runner.parameter_values["Dead lithium decay constant [s-1]"]
            ),
            sei_reference_thickness_m=float(
                p1_runner.parameter_values["Initial SEI thickness [m]"]
            ),
        )
        p1_initial_audit = p1_forward["initial_state_audit"]
        p1_initial_solid_residuals = {
            name: float(p1_initial_audit["solid_lithium_mol"][name])
            - float(value)
            for name, value in asdict(thermal_source_handoff.target_solid_lithium).items()
        }
        p1_initial_solid_residuals["electrolyte_lithium_mol"] = float(
            p1_initial_audit["electrolyte_lithium_mol"]
        ) - float(thermal_source_handoff.target_liquid_lithium_mol)
        p1_initial_pore_residual = float(
            p1_initial_audit["accessible_pore_volume_m3"]
        ) - float(thermal_source_handoff.target_pore_volume_m3)
        p1_initial_state_passed = bool(
            all(
                math.isfinite(value) and abs(value) < LI_CLOSURE_LIMIT_MOL
                for value in p1_initial_solid_residuals.values()
            )
            and p1_initial_pore_residual == 0.0
        )
        p1_step_records = _collect_p1_cycle_step_records(
            solution=p1_solution,
            cycle_number=RPT_CYCLE + 1,
            thermal_config=thermal,
            accessible_fraction=thermal_source_handoff.target_fraction,
            parameter_values=p1_runner.parameter_values,
        )
        p1_short_batch_passed = bool(
            p1_initial_state_passed
            and p1_flux_audit["independent_whole_cell_total_lithium_passed"]
            and p1_flux_audit["all_pool_diagnostics_passed"]
            and p1_heat["heat_balance_passed"]
            and p1_step_records
            and all(record["heat_balance_passed"] for record in p1_step_records)
        )
        p1_short_batch_record.update({
            "thermal_rhs_audit_passed": bool(
                p1_initial_audit.get("lumped_thermal_equation_audit", {}).get(
                    "processed_rhs_passed"
                )
            ),
            "initial_state_lithium_residuals_mol": p1_initial_solid_residuals,
            "raw_initial_pore_volume_residual_m3": p1_initial_pore_residual,
            "initial_state_conservation_passed": p1_initial_state_passed,
            "step_diagnostics": p1_step_records,
            "time_sample_count": sum(
                np.asarray(step.t).size
                for step in (
                    p1_solution.cycles[-1].steps
                    if getattr(p1_solution, "cycles", None)
                    else []
                )
            ),
            "hard_conservation_passed": bool(
                p1_initial_state_passed
                and p1_flux_audit["independent_whole_cell_total_lithium_passed"]
            ),
            "flux_convergence_audit": p1_flux_audit,
            "heat_balance": p1_heat,
            "p1_batch_diagnostics_passed": p1_short_batch_passed,
        })
    else:
        p1_short_batch_record.update({
            "failure_message": p1_forward.get("failure_message"),
            "failure_traceback": p1_forward.get("failure_traceback"),
        })

    configurations = [
        {"axis": "event_output_density", "dt_out_s": value, "solver_tightened": False}
        for value in (2.0, 1.0, 0.5)
    ]
    fine_solver = _tightened_solver_rtol_preserving_registered_atol(
        sim_cfg["solver"]
    )
    configurations.append({
        "axis": "solver_tolerance",
        "dt_out_s": 0.5,
        "solver_tightened": True,
    })
    records = []
    for index, configuration in enumerate(configurations):
        solver_config = fine_solver if configuration["solver_tightened"] else sim_cfg["solver"]
        runner = _initial_placeholder_runner(
            candidate=candidate,
            p0_log10=p0,
            solver_config=solver_config,
            domain_config=domain_cfg,
            reservoir_state=reservoir,
            thermal_config=thermal,
            output_period_s=configuration["dt_out_s"],
            flux_diagnostic_accumulators=True,
        )
        boundary, handoff, mechanical_lam, _ledger = _initial_boundary_and_handoff(
            runner, reservoir.__dict__
        )
        specs = [{
            "phase": "issue38_short_1c_diagnostic_discharge",
            "control": "CC",
            "direction": "discharge",
            "c_rate": 1.0,
            "termination_kind": "duration",
            "duration_s": 20.0,
        }]
        runner._parameter_anchor_active = True
        try:
            forward = runner._run(
                key=f"issue38_flux_convergence_{index}",
                phase="issue38_short_diagnostic",
                cycle_number=RPT_CYCLE,
                protocol_code="H",
                specs=specs,
                starting_solution=None,
                starting_state_provenance={
                    "cell_id": CELL_ID,
                    "rpt_cycle": RPT_CYCLE,
                    "state_kind": "diagnostic_parameter_anchor",
                    "source_matched": False,
                },
                completion_provenance={
                    "cell_id": CELL_ID,
                    "rpt_cycle": RPT_CYCLE,
                    "state_kind": "pybamm_solution",
                    "completed_event": "issue38_short_diagnostic_discharge_complete",
                    "full_rpt_protocol_complete": False,
                    "source_matched": False,
                    "diagnostic_only": True,
                },
            )
        finally:
            runner.__dict__.pop("_parameter_anchor_active", None)
        record = {
            **configuration,
            "solver_rtol": float(solver_config["rtol"]),
            "solver_atol": float(solver_config["atol"]),
            "status": forward.get("status"),
            "failure_message": forward.get("failure_message"),
            "failure_traceback": forward.get("failure_traceback"),
            "diagnostic_prior_coordinates_11d": coordinates.tolist(),
            "diagnostic_only_not_candidate_selection": True,
            "inventory_difference_used_as_flux_integral": False,
        }
        if forward.get("status") != "completed":
            records.append(record)
            continue
        solution = forward["continuation_solution"]
        initial_audit = forward["initial_state_audit"]
        flux_audit = _issue38_short_trajectory_flux_audit(
            solution=solution,
            initial_state_audit=initial_audit,
            parameter_values=runner.parameter_values,
        )
        heat = thermal_and_plating_step_diagnostics(
            solution,
            thermal_config=thermal,
            accessible_fraction=handoff.target_fraction,
            dead_lithium_decay_constant_s=float(
                runner.parameter_values["Dead lithium decay constant [s-1]"]
            ),
            sei_reference_thickness_m=float(
                runner.parameter_values["Initial SEI thickness [m]"]
            ),
        )
        initial_solid = asdict(handoff.target_solid_lithium)
        initial_pool_residuals = {
            name: float(initial_audit["solid_lithium_mol"][name]) - float(value)
            for name, value in initial_solid.items()
        }
        initial_pool_residuals["electrolyte_lithium_mol"] = float(
            initial_audit["electrolyte_lithium_mol"]
        ) - float(handoff.target_liquid_lithium_mol)
        initial_pore_residual = float(
            initial_audit["accessible_pore_volume_m3"]
        ) - float(handoff.target_pore_volume_m3)
        initial_state_passed = bool(
            all(abs(value) < LI_CLOSURE_LIMIT_MOL for value in initial_pool_residuals.values())
            and initial_pore_residual == 0.0
        )
        cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
        steps = list(getattr(cycle, "steps", None) or [])
        record.update({
            "time_sample_count": sum(np.asarray(step.t).size for step in steps),
            "initial_state_lithium_residuals_mol": initial_pool_residuals,
            "raw_initial_pore_volume_residual_m3": initial_pore_residual,
            "initial_state_conservation_passed": initial_state_passed,
            "flux_convergence_audit": flux_audit,
            "heat_balance": heat,
            "hard_conservation_passed": bool(
                initial_state_passed
                and flux_audit["independent_whole_cell_total_lithium_passed"]
            ),
            "thermal_rhs_contact_heating_accounted": bool(
                heat["contact_resistance_heating_zero_asserted"]
                or heat["integrated_contact_resistance_heating_j"] != 0.0
            ),
        })
        record["posthoc_max_abs_pool_residual_mol"] = max(
            abs(float(pool["posthoc_quadrature_residual_mol"]))
            for pool in flux_audit["pools"].values()
        )
        record["model_ode_max_abs_pool_residual_mol"] = max(
            abs(float(pool["model_ode_flux_residual_mol"]))
            for pool in flux_audit["pools"].values()
        )
        records.append(record)

    by_dt = {
        float(row["dt_out_s"]): row
        for row in records
        if row.get("axis") == "event_output_density"
        and row.get("status") == "completed"
    }
    axis1_posthoc = [
        {
            "dt_out_s": dt,
            "max_abs_pool_residual_mol": by_dt[dt].get(
                "posthoc_max_abs_pool_residual_mol"
            ),
        }
        for dt in (2.0, 1.0, 0.5)
        if dt in by_dt
    ]
    tolerance_pair = next(
        (row for row in records if row.get("axis") == "solver_tolerance"),
        None,
    )
    baseline_fine = by_dt.get(0.5)
    solver_axis = None
    if baseline_fine is not None and tolerance_pair is not None:
        solver_axis = {
            "dt_out_s": 0.5,
            "baseline_rtol": baseline_fine["solver_rtol"],
            "tightened_rtol": tolerance_pair["solver_rtol"],
            "baseline_atol": baseline_fine["solver_atol"],
            "tightened_atol": tolerance_pair["solver_atol"],
            "baseline_model_ode_max_abs_pool_residual_mol": baseline_fine[
                "model_ode_max_abs_pool_residual_mol"
            ],
            "tightened_model_ode_max_abs_pool_residual_mol": tolerance_pair.get(
                "model_ode_max_abs_pool_residual_mol"
            ),
            "model_ode_residual_difference_mol": (
                None
                if tolerance_pair.get("model_ode_max_abs_pool_residual_mol") is None
                else abs(
                    float(tolerance_pair["model_ode_max_abs_pool_residual_mol"])
                    - float(baseline_fine["model_ode_max_abs_pool_residual_mol"])
                )
            ),
        }
    posthoc_values = [float(row["max_abs_pool_residual_mol"]) for row in axis1_posthoc]
    posthoc_quadrature_evidence = bool(
        len(posthoc_values) == 3
        and posthoc_values[-1] < posthoc_values[0]
        and all(
            row.get("hard_conservation_passed") is True
            and row.get("flux_convergence_audit", {}).get("all_pool_diagnostics_passed") is True
            for row in records
        )
        and solver_axis is not None
        and solver_axis.get("model_ode_residual_difference_mol") is not None
        and solver_axis["model_ode_residual_difference_mol"] < 1e-9
    )
    all_short_gates = bool(
        len(records) == 4
        and thermal_continuation_gate
        and thermal_cache_compatibility_passed
        and p1_short_batch_passed
        and all(
            row.get("status") == "completed"
            and row.get("hard_conservation_passed") is True
            and row.get("flux_convergence_audit", {}).get("all_pool_diagnostics_passed") is True
            and row.get("heat_balance", {}).get("heat_balance_passed") is True
            for row in records
        )
    )
    summary = {
        "status": "completed" if all_short_gates else "short_physics_probe_failed",
        "task_id": "subtask-r2-track-a-physics-and-wave1b",
        "work_item": "short_event_output_and_solver_tolerance_convergence",
        "event": {
            "phase": "diagnostic-only 1C discharge",
            "duration_s": 20.0,
            "capacity_equivalent_throughput_mah": 20.0 * 3.5 / 3600.0 * 1000.0,
            "event_segmented": True,
        },
        "fixed_diagnostic_prior_proposal": {
            "seed": SEED_11D,
            "sample_report": sample_report,
            "coordinates_11d": coordinates.tolist(),
            "domain_diagnostics": _json_value(domain_report),
            "used_for_candidate_selection": False,
        },
        "event_output_density_axis": axis1_posthoc,
        "solver_tolerance_axis": solver_axis,
        "thermal_continuation_initialization": thermal_continuation_record,
        "thermal_state_cache_compatibility": {
            "p0_p1_cache_contexts_distinct": thermal_cache_contexts_distinct,
            "all_cache_mappings_passed": thermal_cache_compatibility_passed,
            "parameter_axes_changed_for_p1": p1_short_batch_record["changed_axes"],
            "by_parameter_branch": thermal_cache_equivalence,
        },
        "p1_short_batch_diagnostic": p1_short_batch_record,
        "posthoc_quadrature_error_supported": posthoc_quadrature_evidence,
        "residual_source_diagnosis": (
            "posthoc_quadrature_truncation_supported"
            if posthoc_quadrature_evidence
            else "unresolved_model_leak_sign_wetting_or_solver_error"
        ),
        "all_short_physics_gates_passed": all_short_gates,
        "records": records,
        "model_internal_accumulator_contract": {
            "enabled": True,
            "driven_by_physical_flux_expressions": True,
            "whole_inventory_difference_used_as_integral": False,
            "near_zero_exchange_threshold_mol": 1e-6,
            "near_zero_absolute_diagnostic_limit_mol": 1e-9,
            "non_near_zero_relative_diagnostic_target": 1e-6,
            "capacity_conversion": "mAh = mol * F / 3.6",
        },
        **QUALITY_FLAGS,
    }
    atomic_json(summary_path, summary)
    return summary


def run_wave1a2(
    *,
    data_root: str | Path,
    output_dir: str | Path,
    anchor_json: str | Path | None = None,
) -> dict[str, Any]:
    """Run the opt-in lumped thermal mapping, cache, 5H P1, and full RPT checks."""
    from cccv_simulation.wetted_domain_forward import evaluate_wetted_initial_state
    from identification_7d.prior import load_li2025_7d_prior

    data_root_path = Path(data_root).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "1a2_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite Track A Wave 1A-2 summary: {summary_path}")
    prerequisite_paths = (
        output / "1a1_summary.json",
        output / "cell8_rpt100_checkpoint.json",
        output / "cell8_rpt100_isothermal_anchor.pkl",
    )
    if anchor_json is not None and not all(
        path.is_file() and path.stat().st_size > 0 for path in prerequisite_paths
    ):
        anchor_tail = _build_verified_anchor_tail(
            data_root=data_root_path,
            output_dir=output,
            anchor_json=anchor_json,
        )
        if anchor_tail.get("verified_anchor_tail_ready") is not True:
            blocked = {
                "status": "blocked_verified_anchor_tail_gate_failed",
                "task_id": "subtask-r2-track-a-physics-and-wave1b",
                "work_item": "1A-2",
                "anchor_tail_status": anchor_tail.get("status"),
                "anchor_tail_metrics": anchor_tail,
                "all_wave1a_gates_passed": False,
                **QUALITY_FLAGS,
            }
            atomic_json(summary_path, blocked)
            return blocked
    if not all(path.is_file() and path.stat().st_size > 0 for path in prerequisite_paths):
        blocked = {
            "status": "blocked_missing_clean_rpt100_checkpoint",
            "task_id": "subtask-r2-track-a-physics-and-wave1b",
            "work_item": "1A-2",
            "missing_or_empty_prerequisites": [
                str(path) for path in prerequisite_paths
                if not path.is_file() or path.stat().st_size == 0
            ],
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "release_ready": False,
            "exact_waveform_match": False,
            "all_wave1a_gates_passed": False,
        }
        atomic_json(summary_path, blocked)
        return blocked
    prior1a, checkpoint_meta, parent_solution, restored = _restore_checkpoint_solution(
        output_dir=output
    )
    if anchor_json is not None:
        expected_anchor_path = Path(anchor_json).expanduser().resolve(strict=True)
        recorded_anchor = prior1a.get("anchor_source", {}).get("json_path")
        if recorded_anchor != str(expected_anchor_path):
            raise ValueError("existing RPT100 checkpoint was built from a different anchor JSON")
    parent_boundary, parent_handoff = restored
    thermal_electrolyte_multiplier = _electrolyte_multiplier_for_handoff(
        parent_handoff
    )
    root = Path(__file__).resolve().parents[2]
    sim_cfg, base_cfg, domain_cfg, prior_cfg = _load_runtime_configs(root)
    observed_qv, obs_path = load_cell8_rpt100_qv(data_root_path)
    reference = load_cell8_fresh_reference(data_root_path)
    prior_specs = load_li2025_7d_prior(root / "configs/internal/joule_mj1_7d_prior_margins.json")
    p0_log10 = tuple(float(value) for value in checkpoint_meta["candidate"]["seven_d_p0_log10"])
    p1_log10 = p1_plating_perturbation(p0_log10, prior_specs=prior_specs)
    selected_coordinates = tuple(
        float(value) for value in checkpoint_meta["candidate"]["sampling_coordinates_11d"]
    )
    candidate_index = checkpoint_meta["candidate"].get("candidate_index")
    p0_candidate, _physical0, _mechanism0, _reservoir0 = _candidate_parameter_bundle(
        coordinates=selected_coordinates,
        prior_config=prior_cfg,
        mech_config=base_cfg,
        p0_log10=p0_log10,
    )
    p1_candidate, _physical1, _mechanism1, _reservoir1 = _candidate_parameter_bundle(
        coordinates=selected_coordinates,
        prior_config=prior_cfg,
        mech_config=base_cfg,
        p0_log10=p1_log10,
    )
    numerical_isothermal_limit = _run_numerical_isothermal_limit(
        candidate=p0_candidate,
        p0_log10=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reference=reference,
    )
    thermal = lumped_thermal_config()
    thermal_high_h = lumped_thermal_config(
        heat_transfer_coefficient_w_m2_k=HEAT_TRANSFER_COEFFICIENT_W_M2_K * 2
    )

    # The source state and ledgers are immutable inputs to both branches.
    parent_native_y = np.asarray(parent_solution.last_state.y, dtype=np.float64).copy()
    parent_boundary_record = _json_value(asdict(parent_boundary))
    parent_handoff_record = _json_value(asdict(parent_handoff))
    p0_iso_runner = _make_rpt_runner(
        candidate=p0_candidate,
        log10_7d_parameters=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
    )
    p0_thermal_runner = _make_rpt_runner(
        candidate=p0_candidate,
        log10_7d_parameters=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
        thermal_config=thermal,
        flux_diagnostic_accumulators=True,
    )
    p1_thermal_runner = _make_rpt_runner(
        candidate=p1_candidate,
        log10_7d_parameters=p1_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
        thermal_config=thermal,
        flux_diagnostic_accumulators=True,
    )
    high_h_runner = _make_rpt_runner(
        candidate=p0_candidate,
        log10_7d_parameters=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
        thermal_config=thermal_high_h,
        flux_diagnostic_accumulators=True,
    )
    isothermal_key = p0_iso_runner.runtime_context_key()
    p0_thermal_key = p0_thermal_runner.runtime_context_key()
    p1_thermal_key = p1_thermal_runner.runtime_context_key()
    high_h_key = high_h_runner.runtime_context_key()
    cache_key_audit = {
        "isothermal_context_key": isothermal_key,
        "p0_lumped_context_key": p0_thermal_key,
        "p1_lumped_context_key": p1_thermal_key,
        "high_h_lumped_context_key": high_h_key,
        "same_p0_lumped_key_is_stable": p0_thermal_runner.runtime_context_key() == p0_thermal_key,
        "thermal_mode_changes_key": isothermal_key != p0_thermal_key,
        "p0_p1_parameter_change_changes_key": p0_thermal_key != p1_thermal_key,
        "thermal_parameter_change_changes_key": p0_thermal_key != high_h_key,
    }

    thermal_handoff_audit = evaluate_wetted_initial_state(
        p0_thermal_runner.model,
        p0_thermal_runner.parameter_values,
        p0_thermal_runner.solver,
        p0_thermal_runner.var_pts,
        fraction=parent_handoff.target_fraction,
        runtime_cache=p0_thermal_runner.step_runtime_cache,
        runtime_context_key=p0_thermal_key,
        source_solution=parent_solution,
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        allow_thermal_state_handoff=True,
    )
    wet_fraction_heat_audit = evaluate_wetted_initial_state(
        p0_thermal_runner.model,
        p0_thermal_runner.parameter_values,
        p0_thermal_runner.solver,
        p0_thermal_runner.var_pts,
        fraction=0.5,
        runtime_cache=p0_thermal_runner.step_runtime_cache,
        runtime_context_key=p0_thermal_key,
        allow_thermal_state_handoff=True,
    )
    if not wet_fraction_heat_audit["lumped_thermal_equation_audit"][
        "local_heat_source_recomputation_passed"
    ]:
        raise ValueError("f_wet=0.5 thermal source recomputation did not pass")
    p0_cache_entry = p0_thermal_runner.step_runtime_cache.lookup_audit(p0_thermal_key)
    if p0_cache_entry is None:
        raise RuntimeError("P0 lumped model audit was not cached")
    from cccv_simulation.wetted_domain_forward import _remap_solution_to_discretised_y0_with_thermal_state

    cache_initial_y, cache_map_record = _remap_solution_to_discretised_y0_with_thermal_state(
        parent_solution,
        p0_cache_entry["model"],
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        inputs={"Joule MJ1 accessible electrode domain fraction": parent_handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )
    fresh_runner = _make_rpt_runner(
        candidate=p0_candidate,
        log10_7d_parameters=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
        thermal_config=thermal,
        flux_diagnostic_accumulators=True,
    )
    fresh_key = fresh_runner.runtime_context_key()
    fresh_audit = evaluate_wetted_initial_state(
        fresh_runner.model,
        fresh_runner.parameter_values,
        fresh_runner.solver,
        fresh_runner.var_pts,
        fraction=parent_handoff.target_fraction,
        runtime_cache=fresh_runner.step_runtime_cache,
        runtime_context_key=fresh_key,
        source_solution=parent_solution,
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        allow_thermal_state_handoff=True,
    )
    fresh_entry = fresh_runner.step_runtime_cache.lookup_audit(fresh_key)
    if fresh_entry is None:
        raise RuntimeError("fresh lumped model audit was not built")
    fresh_initial_y, fresh_map_record = _remap_solution_to_discretised_y0_with_thermal_state(
        parent_solution,
        fresh_entry["model"],
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        inputs={"Joule MJ1 accessible electrode domain fraction": parent_handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )
    if cache_initial_y.shape != fresh_initial_y.shape:
        raise ValueError("cached and fresh lumped thermal state layouts differ")
    cache_equivalence_max_diff = float(np.max(np.abs(cache_initial_y - fresh_initial_y)))
    p1_cached_audit = evaluate_wetted_initial_state(
        p1_thermal_runner.model,
        p1_thermal_runner.parameter_values,
        p1_thermal_runner.solver,
        p1_thermal_runner.var_pts,
        fraction=parent_handoff.target_fraction,
        runtime_cache=p1_thermal_runner.step_runtime_cache,
        runtime_context_key=p1_thermal_key,
        source_solution=parent_solution,
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        allow_thermal_state_handoff=True,
    )
    p1_cached_entry = p1_thermal_runner.step_runtime_cache.lookup_audit(p1_thermal_key)
    if p1_cached_entry is None:
        raise RuntimeError("P1 lumped model audit was not cached under its parameter key")
    p1_cached_y, p1_cached_map = _remap_solution_to_discretised_y0_with_thermal_state(
        parent_solution,
        p1_cached_entry["model"],
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        inputs={"Joule MJ1 accessible electrode domain fraction": parent_handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )
    fresh_p1_runner = _make_rpt_runner(
        candidate=p1_candidate,
        log10_7d_parameters=p1_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        handoff=parent_handoff,
        thermal_config=thermal,
        flux_diagnostic_accumulators=True,
    )
    fresh_p1_key = fresh_p1_runner.runtime_context_key()
    fresh_p1_audit = evaluate_wetted_initial_state(
        fresh_p1_runner.model,
        fresh_p1_runner.parameter_values,
        fresh_p1_runner.solver,
        fresh_p1_runner.var_pts,
        fraction=parent_handoff.target_fraction,
        runtime_cache=fresh_p1_runner.step_runtime_cache,
        runtime_context_key=fresh_p1_key,
        source_solution=parent_solution,
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        allow_thermal_state_handoff=True,
    )
    fresh_p1_entry = fresh_p1_runner.step_runtime_cache.lookup_audit(fresh_p1_key)
    if fresh_p1_entry is None:
        raise RuntimeError("fresh P1 thermal model audit was not built")
    fresh_p1_y, fresh_p1_map = _remap_solution_to_discretised_y0_with_thermal_state(
        parent_solution,
        fresh_p1_entry["model"],
        electrolyte_multiplier=thermal_electrolyte_multiplier,
        inputs={"Joule MJ1 accessible electrode domain fraction": parent_handoff.target_fraction},
        initial_temperature_k=REFERENCE_TEMPERATURE_K,
    )
    if p1_cached_y.shape != fresh_p1_y.shape:
        raise ValueError("cached and fresh P1 thermal initial state layouts differ")
    p1_cache_equivalence_max_diff = float(np.max(np.abs(p1_cached_y - fresh_p1_y)))
    p1_cache_equivalence_passed = bool(
        np.array_equal(p1_cached_y, fresh_p1_y)
        and p1_cached_audit.get("thermal_state_handoff", {}).get(
            "thermal_state", {}
        ).get("temperature_k")
        == REFERENCE_TEMPERATURE_K
        and fresh_p1_audit.get("thermal_state_handoff", {}).get(
            "thermal_state", {}
        ).get("temperature_k")
        == REFERENCE_TEMPERATURE_K
        and fresh_p1_key == p1_thermal_key
    )
    initial_map_residuals = _initial_map_residuals(thermal_handoff_audit, parent_handoff)
    thermal_handoff_record = thermal_handoff_audit.get("thermal_state_handoff")
    if not isinstance(thermal_handoff_record, Mapping):
        raise ValueError("isothermal-to-lumped initial state mapping was not recorded")

    # The P0 and fine thermal RPT100 runs use the registered 0.1C discharge
    # anchor, then the 0.5C mode. This keeps the start state and the first
    # voltage-limited event consistent with the published RPT100 anchor rule.
    p0_initial_thermal_runner = _initial_placeholder_runner(
        candidate=p0_candidate,
        p0_log10=p0_log10,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        reservoir_state=p0_candidate.reservoir_state,
        thermal_config=thermal,
        flux_diagnostic_accumulators=True,
    )
    p0_boundary, p0_handoff, p0_lam, p0_initial_ledger = _initial_boundary_and_handoff(
        p0_initial_thermal_runner, p0_candidate.reservoir_state.__dict__
    )
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan

    full_rpt100_plan = nominal_rpt_batch_plan(
        RPT_CYCLE, reference, anchor_at_0p1c_discharge=True
    )
    p0_rpt_step_records: list[dict[str, Any]] = []

    def collect_p0_rpt_steps(batch, solution):
        from cccv_simulation.wetted_domain_forward import _fraction_from_solution

        step_records = _collect_p1_step_records(
                solution=solution,
                cycle_number=RPT_CYCLE,
                thermal_config=thermal,
                accessible_fraction=_fraction_from_solution(solution),
                parameter_values=p0_initial_thermal_runner.parameter_values,
                batch_index=batch["batch_index"],
        )
        for record, step_spec in zip(step_records, batch["steps"], strict=True):
            record["protocol_phase"] = _protocol_phase_for_control(
                step_spec.get("control")
            )
            record["candidate_index"] = candidate_index
        p0_rpt_step_records.extend(step_records)

    full_rpt_start = __import__("time").perf_counter()
    p0_full_rpt = _manual_rpt_history(
        runner=p0_initial_thermal_runner,
        plan=full_rpt100_plan,
        candidate=p0_candidate,
        starting_solution=None,
        starting_provenance=None,
        boundary=p0_boundary,
        handoff=p0_handoff,
        mechanical_lam_increment_mol=p0_lam,
        solver_config=sim_cfg["solver"],
        domain_config=domain_cfg,
        thermal_config=thermal,
        first_batch_parameter_anchor=True,
        on_step_solution=collect_p0_rpt_steps,
    )
    full_rpt_runtime_s = __import__("time").perf_counter() - full_rpt_start
    fine_solver_config = None
    if p0_full_rpt.get("status") == "completed":
        fine_solver_config = _tightened_solver_rtol_preserving_registered_atol(
            sim_cfg["solver"]
        )
        max_step = fine_solver_config["max_step_duration"]
        if isinstance(max_step, str):
            fields = max_step.strip().split()
            if len(fields) != 2 or fields[1].lower().rstrip("s") not in {
                "second", "minute", "hour", "day"
            }:
                raise ValueError("registered max_step_duration cannot be halved safely")
            scale_s = {
                "second": 1.0,
                "minute": 60.0,
                "hour": 3600.0,
                "day": 86400.0,
            }[fields[1].lower().rstrip("s")]
            fine_solver_config["max_step_duration"] = float(fields[0]) * scale_s / 2.0
        else:
            fine_solver_config["max_step_duration"] = float(max_step) / 2.0
        fine_runner = _initial_placeholder_runner(
            candidate=p0_candidate,
            p0_log10=p0_log10,
            solver_config=fine_solver_config,
            domain_config=domain_cfg,
            reservoir_state=p0_candidate.reservoir_state,
            thermal_config=thermal,
            flux_diagnostic_accumulators=True,
        )
        fine_boundary, fine_handoff, fine_lam, _fine_ledger = _initial_boundary_and_handoff(
            fine_runner, p0_candidate.reservoir_state.__dict__
        )
        fine_rpt_step_records: list[dict[str, Any]] = []

        def collect_fine_rpt_steps(batch, solution):
            from cccv_simulation.wetted_domain_forward import _fraction_from_solution

            step_records = _collect_p1_step_records(
                    solution=solution,
                    cycle_number=RPT_CYCLE,
                    thermal_config=thermal,
                    accessible_fraction=_fraction_from_solution(solution),
                    parameter_values=fine_runner.parameter_values,
                    batch_index=batch["batch_index"],
            )
            for record, step_spec in zip(step_records, batch["steps"], strict=True):
                record["protocol_phase"] = _protocol_phase_for_control(
                    step_spec.get("control")
                )
                record["candidate_index"] = candidate_index
            fine_rpt_step_records.extend(step_records)

        fine_rpt = _manual_rpt_history(
            runner=fine_runner,
            plan=full_rpt100_plan,
            candidate=p0_candidate,
            starting_solution=None,
            starting_provenance=None,
            boundary=fine_boundary,
            handoff=fine_handoff,
            mechanical_lam_increment_mol=fine_lam,
            solver_config=fine_solver_config,
            domain_config=domain_cfg,
            thermal_config=thermal,
            first_batch_parameter_anchor=True,
            on_step_solution=collect_fine_rpt_steps,
        )
        if fine_rpt.get("status") == "completed":
            thermal_energy_convergence = compare_thermal_energy_convergence(
                p0_rpt_step_records,
                fine_rpt_step_records,
            )
        else:
            thermal_energy_convergence = {
                "status": "fine_RPT_failed",
                "failure_message": fine_rpt.get("failure_message"),
                "fine_completed_step_count": fine_rpt.get("completed_step_count"),
                "thermal_energy_convergence_passed": False,
            }
    else:
        fine_rpt_step_records = []
        fine_rpt = {"status": "not_run_coarse_RPT_failed"}
        thermal_energy_convergence = {
            "status": "not_run_coarse_RPT_failed",
            "thermal_energy_convergence_passed": False,
        }

    # Fork P1 from the clean RPT100 isothermal checkpoint, changing only k_Li.
    # The thermal mapper introduces one named temperature state at 298.15 K.
    p1_state = parent_solution
    p1_provenance = dict(checkpoint_meta["continuation_state_provenance"])
    p1_runner = p1_thermal_runner
    p1_boundary, p1_handoff = parent_boundary, parent_handoff
    p1_mechanical_lam = float(checkpoint_meta["mechanical_lam_increment_mol"])
    p1_cycle_records = []
    p1_step_records = []
    p1_plated_inventory_mol = []
    p1_lithium_residuals = []
    p1_strict_flux_residuals = []
    p1_pore_residuals = []
    p1_runtime_seconds = []
    p1_reload = None
    for cycle in range(101, 106):
        incoming_handoff = p1_handoff
        p1_runner = _rebuild_rpt_runner_for_handoff(
            p1_runner,
            candidate=p1_candidate,
            solver_config=sim_cfg["solver"],
            domain_config=domain_cfg,
            handoff=p1_handoff,
            thermal_config=thermal,
        )
        cycle_start = __import__("time").perf_counter()
        coupled = p1_runner.run_coupled_m_cycle(
            cycle_number=cycle,
            starting_solution=p1_state,
            starting_state_provenance=p1_provenance,
            boundary=p1_boundary,
            mechanical_lam_increment_mol=p1_mechanical_lam,
            ec_partial_molar_volume_m3_mol=float(
                domain_cfg["ec_partial_molar_volume_m3_mol"]
            ),
            cell_id=CELL_ID,
            protocol_code="H",
            history_code="DMMMM",
            allow_counterfactual_transition=True,
        )
        p1_runtime_seconds.append(__import__("time").perf_counter() - cycle_start)
        if coupled.get("status") != "completed":
            raise RuntimeError(f"lumped P1 H cycle {cycle} failed: {coupled.get('status')}")
        initial_balance = _batch_initial_conservation(coupled, incoming_handoff)
        flux_closure = flux_consistent_lithium_closure(
            coupled,
            incoming_handoff=incoming_handoff,
            incoming_boundary=p1_boundary,
            mechanical_lam_before_mol=p1_mechanical_lam,
            parameter_values=p1_runner.parameter_values,
            accessible_fraction=p1_boundary.accessible_fraction,
        )
        p1_lithium_residuals.append(
            float(coupled["whole_cell_lithium_balance_residual_mol"])
        )
        p1_pore_residuals.append(float(initial_balance["raw_pore_volume_residual_m3"]))
        forward = coupled["forward"]
        p1_state_solution = forward["continuation_solution"]
        p1_ode_flux_audit = _issue38_short_trajectory_flux_audit(
            solution=p1_state_solution,
            initial_state_audit=forward["initial_state_audit"],
            parameter_values=p1_runner.parameter_values,
        )
        _p1_ode_flux_residuals, p1_ode_flux_passed = _issue38_ode_flux_gate_residuals(
            p1_ode_flux_audit
        )
        p1_strict_flux_residuals.append(float(
            p1_ode_flux_audit["independent_whole_cell_total_lithium_residual_mol"]
        ))
        q1c_components = _discharge_capacity_components(forward.get("step_results", []))
        cycle_step_records = _collect_p1_cycle_step_records(
                solution=p1_state_solution,
                cycle_number=cycle,
                thermal_config=thermal,
                accessible_fraction=p1_boundary.accessible_fraction,
                parameter_values=p1_runner.parameter_values,
        )
        for record in cycle_step_records:
            record["candidate_index"] = candidate_index
        p1_step_records.extend(cycle_step_records)
        p1_boundary, p1_handoff, p1_mechanical_lam, p1_state, p1_provenance = (
            _handoff_after_coupled_result(coupled)
        )
        p1_plated_inventory_mol.append(float(p1_handoff.target_solid_lithium.plated_mol))
        p1_cycle_records.append({
            "candidate_index": candidate_index,
            "cycle_number": cycle,
            "protocol_code": "H",
            "counterfactual": True,
            "whole_cell_lithium_residual_mol": float(
                coupled["whole_cell_lithium_balance_residual_mol"]
            ),
            "initial_conservation": initial_balance,
            "flux_consistent_lithium_closure": flux_closure,
            "model_internal_flux_audit": p1_ode_flux_audit,
            "model_internal_flux_gate_passed": p1_ode_flux_passed,
            "q_1c_capacity_components": q1c_components,
            "plated_lithium_inventory_mol": p1_plated_inventory_mol[-1],
            "runtime_sec": p1_runtime_seconds[-1],
        })
        if cycle == 101:
            checkpoint_path = _atomic_solution_pickle(
                output / "cell8_p1_lumped_after_h1.pkl", p1_state
            )
            reloaded_h1 = _load_solution_pickle(checkpoint_path)
            difference = float(
                np.max(
                    np.abs(
                        np.asarray(p1_state.last_state.y, dtype=np.float64)
                        - np.asarray(reloaded_h1.last_state.y, dtype=np.float64)
                    )
                )
            )
            p1_reload = {
                "state_path": str(checkpoint_path),
                "max_abs_native_state_difference": difference,
                "exact_native_state_passed": bool(
                    np.array_equal(p1_state.last_state.y, reloaded_h1.last_state.y)
                ),
            }
            p1_state = reloaded_h1.last_state
            atomic_json(
                output / "cell8_p1_lumped_after_h1_checkpoint.json",
                {
                    "schema_version": 1,
                    "cell_id": CELL_ID,
                    "completed_cycle": 101,
                    "protocol_code": "H",
                    "seven_d_log10": list(p1_log10),
                    "thermal_config": thermal,
                    "state_provenance": p1_provenance,
                    **_boundary_payload(p1_boundary, p1_handoff),
                    "mechanical_lam_increment_mol": p1_mechanical_lam,
                    "reload": p1_reload,
                    "quality_flags": dict(QUALITY_FLAGS),
                },
            )
        _emit("lumped_p1_h_cycle_completed", cycle_number=cycle)

    p1_fork_audit = verify_p1_fork_isolation(
        parent_solution=parent_solution,
        parent_native_y_before=parent_native_y,
        parent_boundary_before=parent_boundary_record,
        parent_handoff_before=parent_handoff_record,
        parent_boundary_after=_json_value(asdict(parent_boundary)),
        parent_handoff_after=_json_value(asdict(parent_handoff)),
    )
    p1_parent_unchanged = p1_fork_audit["p1_fork_isolated"]
    p1_shape_changed_axes = np.flatnonzero(
        np.asarray(p1_log10, dtype=np.float64) != np.asarray(p0_log10, dtype=np.float64)
    ).astype(int).tolist()

    p0_batch_records = p0_full_rpt.get("batch_records", [])
    if not isinstance(p0_batch_records, list):
        p0_batch_records = []
    fine_rpt_batch_records = fine_rpt.get("batch_records", [])
    if not isinstance(fine_rpt_batch_records, list):
        fine_rpt_batch_records = []
    combined_li = [
        *p1_lithium_residuals,
        *[
            float(record["whole_cell_lithium_residual_mol"])
            for record in p0_batch_records
            if record.get("whole_cell_lithium_residual_mol") is not None
        ],
        *p1_strict_flux_residuals,
        *p0_full_rpt.get("strict_flux_residuals_mol", []),
        *fine_rpt.get("strict_flux_residuals_mol", []),
    ]
    combined_pore = [
        *p1_pore_residuals,
        *[
            float(record["initial_conservation"]["raw_pore_volume_residual_m3"])
            for record in p0_batch_records
            if isinstance(record.get("initial_conservation"), Mapping)
            and record["initial_conservation"].get("raw_pore_volume_residual_m3") is not None
        ],
        *[
            float(record["initial_conservation"]["raw_pore_volume_residual_m3"])
            for record in fine_rpt_batch_records
            if isinstance(record.get("initial_conservation"), Mapping)
            and record["initial_conservation"].get("raw_pore_volume_residual_m3") is not None
        ],
    ]
    conservation = strict_conservation_gates(
        lithium_residuals_mol=combined_li,
        pore_residuals_m3=combined_pore,
    )
    all_step_diagnostics = [*p1_step_records, *p0_rpt_step_records]
    heat_residuals = [
        float(record["heat_balance_residual_j"])
        for record in all_step_diagnostics
    ]
    max_heat_residual = max((abs(value) for value in heat_residuals), default=None)
    p1_deposition_total = sum(
        float(record["deposition_flux_integral_mol"]) for record in p1_step_records
    )
    p1_stripping_total = sum(
        float(record["stripping_flux_integral_mol"]) for record in p1_step_records
    )
    p1_dead_conversion_total = sum(
        float(record["dead_lithium_conversion_integral_mol"] or 0.0)
        for record in p1_step_records
    )
    p1_net_reversible_return = p1_stripping_total - p1_deposition_total
    plated_benchmarks = {
        str(value): {
            "benchmark_reversible_lithium_mol": value,
            "benchmark_capacity_equivalent_mah": value * FARADAY_C_MOL / 3.6,
            "net_p1_reversible_return_mol": p1_net_reversible_return,
            "net_return_capacity_equivalent_mah": p1_net_reversible_return * FARADAY_C_MOL / 3.6,
            "net_return_minus_benchmark_mol": p1_net_reversible_return - value,
            "maximum_p1_inventory_mol": max(p1_plated_inventory_mol, default=0.0),
            "maximum_p1_inventory_to_benchmark_ratio": (
                max(p1_plated_inventory_mol, default=0.0) / value
            ),
        }
        for value in BENCHMARK_REVERSIBLE_PLATED_LI_MOL
    }
    p1_negative_eta = any(
        record["negative_sei_included_overpotential_observed"]
        for record in p1_step_records
    )
    p1_max_plated_mol = max(p1_plated_inventory_mol, default=0.0)
    rpt_cycle_runtime_s = full_rpt_runtime_s
    full_rpt_complete = bool(
        p0_full_rpt.get("status") == "completed"
        and p0_full_rpt.get("full_rpt_protocol_complete") is True
        and p0_full_rpt.get("completed_step_count") == full_rpt100_plan["step_count"]
        and p0_full_rpt.get("completed_batch_count") == full_rpt100_plan["batch_count"]
    )
    heat_balance_observed = bool(all_step_diagnostics) and all(
        math.isfinite(value) for value in heat_residuals
    )
    all_gates = bool(
        (
            prior1a.get("all_wave1a1_gates_passed") is True
            or prior1a.get("verified_anchor_tail_ready") is True
        )
        and p1_shape_changed_axes == [P1_AXIS_INDEX]
        and p1_parent_unchanged
        and (p1_reload or {}).get("exact_native_state_passed") is True
        and thermal_handoff_record.get("thermal_state", {}).get("mapping")
        in {
            "registered_initial_temperature_from_parameter_values",
            "named_native_temperature_field",
        }
        and cache_equivalence_max_diff == 0.0
        and p1_cache_equivalence_max_diff == 0.0
        and p1_cache_equivalence_passed
        and numerical_isothermal_limit[
            "temperature_qv_and_cutoff_capacity_converge_stepwise"
        ]
        and conservation["lithium_closure_passed"]
        and conservation["pore_exact_zero_passed"]
        and heat_balance_observed
        and all(
            record["heat_balance_passed"]
            for record in all_step_diagnostics
        )
        and thermal_energy_convergence[
            "thermal_energy_convergence_passed"
        ]
        and p0_full_rpt.get("model_internal_flux_diagnostics_passed") is True
        and fine_rpt.get("model_internal_flux_diagnostics_passed") is True
        and all(record.get("model_internal_flux_gate_passed") is True for record in p1_cycle_records)
        and full_rpt_complete
        and len(p1_cycle_records) == 5
    )
    candidate_indexed_conservation_results = [{
        "candidate_index": candidate_index,
        "run_role": "wave1a2_common_parent_and_counterfactual_branches",
        "capacity_error_mah": float(prior1a["clean_tail"]["m1_gate"]["e0_mAh"]),
        "initial_state_conservation": initial_map_residuals,
        "whole_cell_total_lithium_residuals_mol": [
            {
                "run_id": f"lumped_p1_cycle_{record['cycle_number']}",
                "residual_mol": record.get("whole_cell_lithium_residual_mol"),
            }
            for record in p1_cycle_records
        ] + [
            {
                "run_id": f"lumped_p0_rpt_batch_{record.get('batch_index')}",
                "residual_mol": record.get("whole_cell_lithium_residual_mol"),
            }
            for record in p0_batch_records
        ],
        "per_pool_flux_residuals_mol": [
            {
                "run_id": f"lumped_p1_cycle_{record['cycle_number']}",
                "residuals_mol": record.get(
                    "flux_consistent_lithium_closure", {}
                ).get("per_pool_flux_residuals_mol"),
            }
            for record in p1_cycle_records
        ] + [
            {
                "run_id": f"lumped_p0_rpt_batch_{record.get('batch_index')}",
                "residuals_mol": record.get(
                    "flux_consistent_lithium_closure", {}
                ).get("per_pool_flux_residuals_mol"),
            }
            for record in p0_batch_records
        ],
        "raw_pore_volume_residuals_m3": [
            {
                "run_id": f"lumped_p1_cycle_{record['cycle_number']}",
                "residual_m3": record.get("initial_conservation", {}).get(
                    "raw_pore_volume_residual_m3"
                ),
            }
            for record in p1_cycle_records
        ] + [
            {
                "run_id": f"lumped_p0_rpt_batch_{record.get('batch_index')}",
                "residual_m3": record.get("initial_conservation", {}).get(
                    "raw_pore_volume_residual_m3"
                ),
            }
            for record in p0_batch_records
        ],
    }]
    metrics = {
        "m1_replay_error_mah": float(
            prior1a["clean_tail"]["m1_gate"]["e0_mAh"]
        ),
        "max_abs_li_residual_mol": conservation["max_abs_lithium_residual_mol"],
        "raw_max_abs_pore_residual_m3": conservation[
            "raw_max_abs_pore_volume_residual_m3"
        ],
        "pore_exact_zero_passed": conservation["pore_exact_zero_passed"],
        "heat_balance_residual_j": max_heat_residual,
        "isothermal_limit_convergence_passed": numerical_isothermal_limit[
            "temperature_qv_and_cutoff_capacity_converge_stepwise"
        ],
        "cache_equivalence_max_diff": cache_equivalence_max_diff,
        "p1_cache_equivalence_max_diff": p1_cache_equivalence_max_diff,
        "lumped_sec_per_cycle": float(np.median(p1_runtime_seconds)) if p1_runtime_seconds else None,
        "lumped_sec_per_rpt": rpt_cycle_runtime_s,
        "p1_max_plated_mol": p1_max_plated_mol,
        "p1_deposition_mol": p1_deposition_total,
        "p1_stripping_mol": p1_stripping_total,
        "p1_dead_lithium_conversion_mol": p1_dead_conversion_total,
        "p1_net_reversible_plated_lithium_return_mol": p1_net_reversible_return,
        "p1_net_reversible_return_capacity_equivalent_mah": (
            p1_net_reversible_return * FARADAY_C_MOL / 3.6
        ),
        "p1_negative_overpotential_observed": bool(p1_negative_eta),
        "all_wave1a_gates_passed": all_gates,
    }
    summary = {
        "status": p0_full_rpt.get("status", "failed"),
        "task_id": "subtask-r2-track-a-physics-and-wave1b",
        "work_item": "1A-2",
        "cell_id": CELL_ID,
        "candidate_index": candidate_index,
        "source_checkpoint": str(output / "cell8_rpt100_isothermal_anchor.pkl"),
        "source_checkpoint_provenance": checkpoint_meta["continuation_state_provenance"],
        "source_observation_path": str(obs_path),
        "thermal_config": thermal,
        "thermal_parameters": p1_thermal_runner.thermal_parameter_audit,
        "thermal_state_handoff": {
            "audit": thermal_handoff_audit.get("thermal_state_handoff"),
            "electrolyte_concentration_multiplier": thermal_electrolyte_multiplier,
            "target_layout": thermal_handoff_audit.get("thermal_state_layout"),
            "initial_mapping_residuals": initial_map_residuals,
            "processed_temperature_rhs": thermal_handoff_audit.get(
                "lumped_thermal_equation_audit"
            ),
            "f_wet_half_source_recomputation": wet_fraction_heat_audit.get(
                "lumped_thermal_equation_audit"
            ),
        },
        "isothermal_limit": {
            **_thermal_candidate_metrics(p0_log10, p1_log10),
            **numerical_isothermal_limit,
        },
        "cache_audit": cache_key_audit,
        "cache_equivalence": {
            "cached_fresh_max_abs_initial_state_difference": cache_equivalence_max_diff,
            "exactly_equal": bool(np.array_equal(cache_initial_y, fresh_initial_y)),
            "cached_audit": thermal_handoff_audit,
            "fresh_audit": fresh_audit,
            "cached_state_mapping": cache_map_record,
            "fresh_state_mapping": fresh_map_record,
            "cache_reuse_status": "mandatory runtime reuse; compared against a fresh-cache model build",
            "p1_cached_fresh_max_abs_initial_state_difference": p1_cache_equivalence_max_diff,
            "p1_cached_fresh_initial_state_exactly_equal": bool(
                np.array_equal(p1_cached_y, fresh_p1_y)
            ),
            "p1_cached_context_key": p1_thermal_key,
            "p1_fresh_context_key": fresh_p1_key,
            "p1_cache_key_stable": fresh_p1_key == p1_thermal_key,
            "p1_cached_audit": p1_cached_audit,
            "p1_fresh_audit": fresh_p1_audit,
            "p1_cached_state_mapping": p1_cached_map,
            "p1_fresh_state_mapping": fresh_p1_map,
            "p1_cache_equivalence_passed": p1_cache_equivalence_passed,
        },
        "p1_fork": {
            "p0_log10": list(p0_log10),
            "p1_log10": list(p1_log10),
            "changed_axes": p1_shape_changed_axes,
            "parent_state_and_inventory_unchanged": bool(p1_parent_unchanged),
            "fork_isolation_audit": p1_fork_audit,
            "parent_handoff_before": parent_handoff_record,
            "parent_handoff_after": _json_value(asdict(parent_handoff)),
            "h_cycles": p1_cycle_records,
            "runtime_sec_per_cycle": p1_runtime_seconds,
            "step_diagnostics": p1_step_records,
            "reload_continuation": p1_reload,
            "plated_lithium_inventory_mol_by_cycle": p1_plated_inventory_mol,
            "max_plated_lithium_inventory_mol": p1_max_plated_mol,
            "benchmark_comparison": plated_benchmarks,
            "directional_flux_totals": {
                "deposition_D_mol": p1_deposition_total,
                "stripping_S_mol": p1_stripping_total,
                "dead_conversion_G_mol": p1_dead_conversion_total,
                "net_reversible_return_S_minus_D_mol": p1_net_reversible_return,
                "direct_return_separated_from_cutoff_and_polarization_capacity": True,
            },
        },
        "anchor_discharge_p0_lumped_rpt": {
            "rpt_cycle": 100,
            "anchor_at_0p1c_discharge": True,
            "expected_batch_count": int(full_rpt100_plan["batch_count"]),
            "expected_step_count": int(full_rpt100_plan["step_count"]),
            "protocol_scope": "registered_0p1c_full_discharge_anchor_then_0p5c_mode",
            "status": p0_full_rpt.get("status"),
            "accepted_batch_count": p0_full_rpt.get("completed_batch_count"),
            "completed_step_count": p0_full_rpt.get("completed_step_count"),
            "full_rpt_protocol_complete": p0_full_rpt.get("full_rpt_protocol_complete"),
            "failed_batch_index": p0_full_rpt.get("failed_batch_index"),
            "forward_status": p0_full_rpt.get("forward_status"),
            "scope": (
                p0_full_rpt.get("continuation_state_provenance", {}).get("scope")
                if isinstance(p0_full_rpt.get("continuation_state_provenance"), Mapping)
                else None
            ),
            "batch_records": [
                {"candidate_index": candidate_index, **record}
                for record in p0_batch_records
            ],
            "preparation_prefix_reconstructed": False,
            "runtime_sec": rpt_cycle_runtime_s,
            "failure_message": p0_full_rpt.get("failure_message"),
            "failure_traceback": p0_full_rpt.get("failure_traceback"),
            "forward_failure_step_diagnostic": p0_full_rpt.get(
                "forward_failure_step_diagnostic"
            ),
            "boundary_update": p0_full_rpt.get("boundary_update"),
            "dryout_observables": p0_full_rpt.get("dryout_observables"),
            "initial_liquid_inventory_ledger": p0_initial_ledger,
            "step_diagnostics": p0_rpt_step_records,
        },
        "fine_thermal_energy_convergence": {
            "fine_solver_config": fine_solver_config,
            "status": fine_rpt.get("status"),
            "completed_step_count": fine_rpt.get("completed_step_count"),
            "completed_batch_count": fine_rpt.get("completed_batch_count"),
            "model_internal_flux_diagnostics_passed": fine_rpt.get(
                "model_internal_flux_diagnostics_passed"
            ),
            "model_internal_flux_audit_count": fine_rpt.get(
                "model_internal_flux_audit_count"
            ),
            "model_internal_flux_batch_records": [
                {
                    "batch_index": record.get("batch_index"),
                    "model_internal_flux_gate_passed": record.get(
                        "model_internal_flux_gate_passed"
                    ),
                    "model_internal_flux_audit": record.get("model_internal_flux_audit"),
                }
                for record in fine_rpt_batch_records
            ],
            "thermal_energy_convergence": thermal_energy_convergence,
            "step_diagnostics": fine_rpt_step_records,
        },
        "conservation_gates": conservation,
        "candidate_indexed_conservation_results": candidate_indexed_conservation_results,
        "strict_flux_residuals_by_candidate_index": {
            str(candidate_index): [
                *p1_strict_flux_residuals,
                *p0_full_rpt.get("strict_flux_residuals_mol", []),
                *fine_rpt.get("strict_flux_residuals_mol", []),
            ]
        },
        "raw_pore_volume_residuals_by_candidate_index": {
            str(candidate_index): combined_pore
        },
        "strict_flux_residuals_mol": [
            *p1_strict_flux_residuals,
            *p0_full_rpt.get("strict_flux_residuals_mol", []),
            *fine_rpt.get("strict_flux_residuals_mol", []),
        ],
        "metrics": metrics,
        "quality_flags": dict(QUALITY_FLAGS),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "all_wave1a_gates_passed": all_gates,
    }
    atomic_json(summary_path, summary)
    return summary


WAVE1B_ARM_NAMES = ("iso_P0", "lumped_P0", "iso_P1", "lumped_P1")


def _wave1b_forward_factory(thermal_config: Mapping[str, Any] | None):
    from cccv_simulation.wetted_domain_forward import JouleMj1WettedDomainForward

    def factory(**kwargs):
        kwargs["flux_diagnostic_accumulators"] = thermal_config is not None
        kwargs["native_state_vector_initialization"] = thermal_config is None
        if thermal_config is not None:
            kwargs["thermal_config"] = dict(thermal_config)
        return JouleMj1WettedDomainForward(**kwargs)

    return factory


def _wave1b_new_engine(
    *,
    candidate,
    parent_solution,
    boundary,
    handoff,
    mechanical_lam_increment_mol: float,
    state_provenance: Mapping[str, Any],
    model_time_s: float,
    solver_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
    thermal_config: Mapping[str, Any] | None,
):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine
    from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver

    return JouleMj1CCCVEngine(
        candidate=candidate,
        state=parent_solution,
        boundary=boundary,
        pending_handoff=handoff,
        mechanical_lam_increment_mol=float(mechanical_lam_increment_mol),
        model_time_s=float(model_time_s),
        state_provenance=dict(state_provenance),
        protocol_history="DMMHD",
        solver_factory=lambda: build_registered_idaklu_solver(
            rtol=float(solver_config["rtol"]),
            atol=float(solver_config["atol"]),
            root_tol=float(solver_config["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_config["registered_algebraic_root_step_tol"]),
        ),
        var_pts=solver_config["var_pts"],
        amount_tolerance_mol=float(domain_config["amount_tolerance_mol"]),
        volume_tolerance_m3=float(domain_config["volume_tolerance_m3"]),
        ec_partial_molar_volume_m3_mol=float(
            domain_config["ec_partial_molar_volume_m3_mol"]
        ),
        max_step_duration=solver_config["max_step_duration"],
        forward_factory=_wave1b_forward_factory(thermal_config),
        seven_d_source={
            "source_kind": "Li2025 prior mode",
            "role": "registered seven-dimensional prior mode with only axis 3 changed for P1",
        },
    )


def _wave1b_save_checkpoint(
    *,
    checkpoint_dir: Path,
    node: str,
    arm: str,
    engine,
    sampling_coordinates_11d: Sequence[float],
    thermal_config: Mapping[str, Any] | None,
    source_checkpoint: Path,
) -> dict[str, str]:
    if not node or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for character in node):
        raise ValueError("Wave 1B checkpoint node must be a portable name")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    state_path = checkpoint_dir / f"{node}.pkl"
    metadata_path = checkpoint_dir / f"{node}.json"
    if state_path.exists() or metadata_path.exists():
        raise FileExistsError(f"refusing to overwrite Wave 1B checkpoint {node!r}")
    _atomic_solution_pickle(state_path, engine.state)
    metadata = {
        "schema_version": 1,
        "contract_digest": CONTRACT_DIGEST,
        "run_id": RUN_ID,
        "round": ROUND,
        "work_item": "1B",
        "cell_id": CELL_ID,
        "arm": arm,
        "node": node,
        "completed_cycle": int(engine.last_accepted_cycle),
        "completed_rpt_cycle": engine.state_provenance.get("rpt_cycle"),
        "state_path": str(state_path),
        "source_rpt100_checkpoint": str(source_checkpoint),
        "sampling_coordinates_11d": [float(value) for value in sampling_coordinates_11d],
        "seven_d_log10": [float(value) for value in engine.log10_7d_parameters],
        "thermal_config": None if thermal_config is None else dict(thermal_config),
        "model_time_s": engine.model_time_s,
        "state_provenance": _json_value(engine.state_provenance),
        **_boundary_payload(engine.boundary, engine._pending_handoff),
        "mechanical_lam_increment_mol": engine.mechanical_lam_increment_mol,
        "quality_flags": dict(QUALITY_FLAGS),
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
    atomic_json(metadata_path, metadata)
    return {"metadata": str(metadata_path), "state": str(state_path)}


def _wave1b_atomic_progress(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.pending")
    pending.write_text(
        json.dumps(_json_value(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)
    return path


def _wave1b_restore_checkpoint(
    *,
    metadata_path: str | Path,
    arm: str,
    seed_engine,
    expected_sampling_coordinates_11d: Sequence[float],
    expected_thermal_config: Mapping[str, Any] | None,
):
    metadata_file = Path(metadata_path).expanduser().resolve(strict=True)
    metadata = load_json_object(metadata_file)
    if (
        metadata.get("contract_digest") != CONTRACT_DIGEST
        or metadata.get("run_id") != RUN_ID
        or metadata.get("work_item") != "1B"
        or metadata.get("cell_id") != CELL_ID
        or metadata.get("arm") != arm
    ):
        raise ValueError("Wave 1B checkpoint identity differs from the requested arm/contract")
    if tuple(metadata.get("sampling_coordinates_11d", ())) != tuple(
        float(value) for value in expected_sampling_coordinates_11d
    ):
        raise ValueError("Wave 1B checkpoint 11D coordinates differ from the clean parent")
    expected_thermal = None if expected_thermal_config is None else dict(expected_thermal_config)
    if metadata.get("thermal_config") != expected_thermal:
        raise ValueError("Wave 1B checkpoint thermal context differs from the requested arm")
    state = _load_solution_pickle(metadata["state_path"])
    boundary, handoff = _restore_boundary(metadata)
    from cccv_simulation.step_runtime_cache import StepRuntimeCache

    seed_engine._state = state
    seed_engine._state_provenance = dict(metadata["state_provenance"])
    seed_engine.boundary = boundary
    seed_engine._pending_handoff = handoff
    seed_engine.mechanical_lam_increment_mol = float(
        metadata["mechanical_lam_increment_mol"]
    )
    seed_engine._model_time_s = float(metadata["model_time_s"])
    seed_engine._counterfactual_action_history = list(
        seed_engine._state_provenance.get("counterfactual_action_history", ())
    )
    seed_engine._counterfactual_planned_actions = []
    seed_engine.counterfactual_protocol_code = None
    seed_engine._step_runtime_cache = StepRuntimeCache()
    seed_engine._terminal = False
    return seed_engine, metadata


def _wave1b_step_records(
    *,
    solution,
    cycle_number: int,
    protocol_code: str,
    branch: str,
    thermal_config: Mapping[str, Any] | None,
    parameter_values,
    accessible_fraction: float,
    model_time_offset_s: float,
    include_trace: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, float]]:
    from configs.cell_specs.lg_mj1_spec import AREA, L_N
    from cccv_simulation.dryout_observables import _normalized_axial_weights

    cycle = solution.cycles[-1] if getattr(solution, "cycles", None) else solution
    steps = list(getattr(cycle, "steps", None) or [])
    if not steps:
        raise ValueError("Wave 1B diagnostics require the native six-step CCCV solution")
    gamma0 = float(parameter_values["Dead lithium decay constant [s-1]"])
    sei_reference = float(parameter_values["Initial SEI thickness [m]"])
    step_rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    totals = {"deposition_mol": 0.0, "stripping_mol": 0.0, "dead_conversion_mol": 0.0}
    elapsed_s = 0.0
    for index, step in enumerate(steps):
        times = np.asarray(step.t, dtype=np.float64).reshape(-1)
        if times.size < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError("Wave 1B step diagnostics require finite increasing time samples")
        plating = _solution_series(step, PLATING_JV_VARIABLE, expected_time_count=times.size)
        volume = float(accessible_fraction) * float(AREA) * float(L_N)
        deposition = float(
            np.trapezoid(np.maximum(-plating, 0.0), times) * volume / FARADAY_C_MOL
        )
        stripping = float(
            np.trapezoid(np.maximum(plating, 0.0), times) * volume / FARADAY_C_MOL
        )
        sei_variable = step["Negative SEI thickness [m]"]
        plated_variable = step["Negative lithium plating concentration [mol.m-3]"]
        sei = np.asarray(sei_variable.entries, dtype=np.float64)
        plated = np.asarray(plated_variable.entries, dtype=np.float64)
        if sei.ndim == 1:
            sei = sei.reshape(-1, times.size)
        if plated.ndim == 1:
            plated = plated.reshape(-1, times.size)
        model = step.all_models[-1]
        mesh_container = getattr(model, "mesh", None)
        try:
            mesh = mesh_container["negative electrode"] if mesh_container is not None else None
        except (KeyError, TypeError):
            mesh = None
        weights = _normalized_axial_weights(
            sei.shape[0], sei_variable, plated_variable, mesh,
            submesh_name="negative electrode", model=model,
        )
        dead_rate = float(accessible_fraction) * float(AREA) * float(L_N) * (
            weights @ ((gamma0 * sei_reference / sei) * plated)
        )
        dead_conversion = float(np.trapezoid(dead_rate, times))
        phi = np.asarray(step[PLATING_PHI_VARIABLE].entries, dtype=np.float64)
        sei_eta = np.asarray(step[PLATING_SEI_ETA_VARIABLE].entries, dtype=np.float64)
        eta = -(phi + sei_eta)
        try:
            temperature = _solution_series(
                step, TEMPERATURE_VARIABLE, expected_time_count=times.size
            )
            temperature_source = "native_lumped_state" if thermal_config is not None else "registered_isothermal_state"
        except (KeyError, ValueError):
            if thermal_config is not None:
                raise
            temperature = np.full(times.size, REFERENCE_TEMPERATURE_K, dtype=np.float64)
            temperature_source = "registered_isothermal_parameter"
        phase = str(
            getattr(step, "_step_name", None)
            or getattr(step, "termination", None)
            or f"step_{index}"
        )
        step_duration_s = float(times[-1] - times[0])
        absolute_start_s = float(model_time_offset_s) + elapsed_s
        absolute_end_s = absolute_start_s + step_duration_s
        step_rows.append({
            "cycle": int(cycle_number),
            "protocol_code": protocol_code,
            "branch": branch,
            "step_index": index,
            "phase": phase,
            "time_start_s": absolute_start_s,
            "time_end_s": absolute_end_s,
            "temperature_start_k": float(temperature[0]),
            "temperature_end_k": float(temperature[-1]),
            "temperature_source": temperature_source,
            "plating_overpotential_min_v": float(np.min(eta)),
            "plating_overpotential_max_v": float(np.max(eta)),
            "deposition_mol": deposition,
            "stripping_mol": stripping,
            "dead_lithium_conversion_mol": dead_conversion,
            "heat_balance": (
                thermal_and_plating_step_diagnostics(
                    step,
                    thermal_config=thermal_config,
                    accessible_fraction=accessible_fraction,
                    dead_lithium_decay_constant_s=gamma0,
                    sei_reference_thickness_m=sei_reference,
                )
                if thermal_config is not None
                else None
            ),
        })
        totals["deposition_mol"] += deposition
        totals["stripping_mol"] += stripping
        totals["dead_conversion_mol"] += dead_conversion
        if include_trace:
            voltage = _solution_series(step, "Terminal voltage [V]", expected_time_count=times.size)
            current = _solution_series(step, "Current [A]", expected_time_count=times.size)
            traces.append({
                "cycle": int(cycle_number),
                "protocol_code": protocol_code,
                "branch": branch,
                "phase": phase,
                "time_s": (absolute_start_s + times - times[0]).tolist(),
                "voltage_v": voltage.tolist(),
                "current_a": current.tolist(),
                "temperature_k": temperature.tolist(),
            })
        elapsed_s += step_duration_s
    return step_rows, traces, totals


def _wave1b_cycle_capacity(record: Mapping[str, Any]) -> dict[str, Any]:
    components = _discharge_capacity_components(
        (record.get("forward") or {}).get("step_results", [])
    )
    return {
        "cycle": int(record["cycle_number"]),
        "protocol_code": str(record["protocol_code"]),
        "q_cc_ah": components["q_cc_ah"],
        "q_cv_ah": components["q_cv_ah"],
        "q_1c_ah": components["q_total_ah"],
        "q_total_ah": components["q_total_ah"],
        "whole_cell_lithium_residual_mol": record.get(
            "whole_cell_lithium_balance_residual_mol"
        ),
        "duration_s": record.get("completed_model_time_s"),
        "model_time_s": record.get("model_time_s"),
        "pore_volume_residual_m3": (
            record.get("boundary_update", {}).get("diagnostics", {}).get(
                "physical_pore_volume_conservation_residual_m3"
            )
            if isinstance(record.get("boundary_update"), Mapping) else None
        ),
    }


def _wave1b_discharge_capacity(step_results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    from cccv_simulation.round5_hd_contrast import extract_cc_cv_discharge

    return extract_cc_cv_discharge(step_results)


def _wave1b_run_cycles(
    *,
    engine,
    cycles: Sequence[int],
    forced_code: str | None,
    branch: str,
    thermal_config: Mapping[str, Any] | None,
    raw: dict[str, Any],
    primary: bool,
    trace_cycles: set[int],
) -> tuple[bool, dict[str, float]]:
    totals = {"deposition_mol": 0.0, "stripping_mol": 0.0, "dead_conversion_mol": 0.0}
    if branch in {"H_381_400", "D_381_400"}:
        inherited = raw["cumulative_by_branch"].get("h380_parent")
    elif branch.startswith("nominal_"):
        inherited = raw["cumulative_by_branch"].get("nominal_primary")
    elif branch.startswith("H_rpt"):
        inherited = raw["cumulative_by_branch"].get("H_rpt") or raw["cumulative_by_branch"].get("H_381_400")
    elif branch.startswith("D_rpt"):
        inherited = raw["cumulative_by_branch"].get("D_rpt") or raw["cumulative_by_branch"].get("D_381_400")
    else:
        inherited = None
    branch_cumulative = dict(inherited or {
        "deposition_mol": 0.0,
        "stripping_mol": 0.0,
        "dead_conversion_mol": 0.0,
    })
    raw["cumulative_by_branch"][branch] = branch_cumulative
    for cycle_number in cycles:
        before_model_time = engine.model_time_s
        record = engine.run_cycle(
            int(cycle_number), explicit_protocol_code=forced_code
        )
        if record.get("status") != "completed" or record.get("accepted_for_continuation") is not True:
            raw.setdefault("failures", []).append({
                "stage": "cccv_cycle",
                "cycle": int(cycle_number),
                "branch": branch,
                "status": record.get("status"),
                "failure_message": record.get("failure_message"),
                "failure_traceback": record.get("failure_traceback"),
            })
            return False, totals
        row = _wave1b_cycle_capacity(record)
        row["branch"] = branch
        raw["branch_cycle_capacity_rows"].append(row)
        if primary:
            raw["cycle_capacity_rows"].append(row)
        total_li = record.get("whole_cell_lithium_balance_residual_mol")
        pore_residual = row.get("pore_volume_residual_m3")
        native_model = engine.state.all_models[-1]
        accumulator_enabled = bool(
            getattr(native_model, "_issue38_flux_diagnostic_accumulators", {}).get("enabled")
        )
        ode_audit = None
        ode_residuals: list[float] = []
        ode_passed = None
        if accumulator_enabled:
            ode_audit = _issue38_short_trajectory_flux_audit(
                solution=engine.state,
                initial_state_audit=(record.get("forward") or {}).get("initial_state_audit"),
                parameter_values=engine.parameter_values,
            )
            ode_residuals, ode_passed = _issue38_ode_flux_gate_residuals(ode_audit)
        cycle_gate = {
            "cycle": int(cycle_number),
            "branch": branch,
            "whole_cell_lithium_residual_mol": total_li,
            "raw_pore_volume_residual_m3": pore_residual,
            "per_pool_ode_flux_residuals_mol": ode_residuals,
            "posthoc_per_pool_flux_residuals_mol": (
                ((record.get("forward") or {}).get("flux_consistent_lithium_closure") or {})
                .get("all_strict_lithium_residuals_mol")
            ),
            "per_pool_flux_closure_is_diagnostic": not accumulator_enabled,
            "model_internal_flux_audit": ode_audit,
            "passed": bool(
                total_li is not None
                and math.isfinite(float(total_li))
                and abs(float(total_li)) < LI_CLOSURE_LIMIT_MOL
                and pore_residual == 0.0
                and (ode_passed is True if accumulator_enabled else True)
            ),
        }
        raw.setdefault("conservation_rows", []).append(cycle_gate)
        if cycle_gate["passed"] is not True:
            raw.setdefault("failures", []).append({
                "stage": "cccv_cycle_conservation_gate",
                **cycle_gate,
            })
            return False, totals
        components = _discharge_capacity_components(
            (record.get("forward") or {}).get("step_results", [])
        )
        raw["cc_cv_rows"].append({
            "cycle": int(cycle_number),
            "rpt_cycle": None,
            "branch": branch,
            "rate_c": 1.0,
            "q_cc_ah": components["q_cc_ah"],
            "q_cv_ah": components["q_cv_ah"],
            "q_total_ah": components["q_total_ah"],
            "status": "completed",
        })
        if cycle_number in (201, 301, 401):
            recovery_row = next((
                item for item in reversed(raw["rpt_recovery_rows"])
                if item.get("rpt_cycle") == cycle_number - 1
                and item.get("branch") == branch
            ), None)
            if recovery_row is not None:
                previous_rows = [
                    item for item in raw["branch_cycle_capacity_rows"]
                    if int(item.get("cycle", -1)) == cycle_number - 1
                ]
                if cycle_number == 401:
                    action_prefix = branch.split("_", 1)[0]
                    previous_rows = [
                        item for item in previous_rows
                        if item.get("branch") == f"{action_prefix}_381_400"
                    ] or previous_rows
                q_previous = float(previous_rows[-1]["q_1c_ah"]) if previous_rows else None
                recovery_row["q_1c_ah"] = components["q_total_ah"]
                recovery_row["j_mAh"] = (
                    None if q_previous is None
                    else (components["q_total_ah"] - q_previous) * 1000.0
                )
                recovery_row["g_mAh"] = (
                    None if recovery_row.get("q_0p1c_ah") is None
                    else (components["q_total_ah"] - float(recovery_row["q_0p1c_ah"])) * 1000.0
                )
        step_rows, traces, integrals = _wave1b_step_records(
            solution=engine.state,
            cycle_number=int(cycle_number),
            protocol_code=str(record["protocol_code"]),
            branch=branch,
            thermal_config=thermal_config,
            parameter_values=engine.parameter_values,
            accessible_fraction=float(engine.boundary.accessible_fraction),
            model_time_offset_s=before_model_time,
            include_trace=int(cycle_number) in trace_cycles,
        )
        raw["step_flux_rows"].extend(step_rows)
        raw["time_traces"].extend(traces)
        for key, value in integrals.items():
            totals[key] += value
            branch_cumulative[key] = float(branch_cumulative.get(key, 0.0)) + value
        inventory = _wave1b_record_end_inventory(engine)
        raw["lithium_flux_rows"].append({
            "cycle": int(cycle_number),
            "branch": branch,
            "time_s": engine.model_time_s,
            "reversible_plated_li_mol": inventory["plated_li_mol_end"],
            "dead_li_mol": inventory["dead_li_mol_end"],
            "deposition_mol": branch_cumulative["deposition_mol"],
            "stripping_mol": branch_cumulative["stripping_mol"],
            "dead_conversion_mol": branch_cumulative["dead_conversion_mol"],
        })
        if primary:
            raw["cumulative_by_branch"]["nominal_primary"] = dict(branch_cumulative)
    return True, totals


def _wave1b_record_end_inventory(engine) -> dict[str, float]:
    from cccv_simulation.round5_hd_contrast import _record_end_inventory

    return _record_end_inventory(engine)


def _wave1b_run_rpt(
    *,
    engine,
    rpt_cycle: int,
    reference: Mapping[str, Any],
    observed_qv: np.ndarray,
    thermal_config: Mapping[str, Any] | None,
    raw: dict[str, Any],
    branch: str,
    trace_batches: bool = True,
) -> dict[str, Any]:
    from cccv_simulation.rpt_protocol import rebuild_boundary_and_handoff, run_nominal_rpt

    incoming_mode = (
        "counterfactual_cccv"
        if engine._is_counterfactual_branch()
        else "nominal_cccv"
    )
    elapsed = 0.0
    current_boundary = [engine.boundary]
    current_handoff = [engine._pending_handoff]
    current_mechanical_lam = [engine.mechanical_lam_increment_mol]

    def collect_batch(batch, solved):
        nonlocal elapsed
        plan_batch = batch.get("batch", batch)
        coupled_record = {**dict(batch), "forward": solved}
        try:
            initial_conservation = _batch_initial_conservation(
                coupled_record, current_handoff[0]
            )
            flux_closure = flux_consistent_lithium_closure(
                coupled_record,
                incoming_handoff=current_handoff[0],
                incoming_boundary=current_boundary[0],
                mechanical_lam_before_mol=float(current_mechanical_lam[0]),
                parameter_values=engine.parameter_values,
                accessible_fraction=float(current_boundary[0].accessible_fraction),
            )
            solution = solved["continuation_solution"]
            model = solution.all_models[-1]
            accumulator_enabled = bool(
                getattr(model, "_issue38_flux_diagnostic_accumulators", {}).get("enabled")
            )
            ode_audit = None
            ode_residuals: list[float] = []
            ode_passed = None
            if accumulator_enabled:
                ode_audit = _issue38_short_trajectory_flux_audit(
                    solution=solution,
                    initial_state_audit=solved["initial_state_audit"],
                    parameter_values=engine.parameter_values,
                )
                ode_residuals, ode_passed = _issue38_ode_flux_gate_residuals(ode_audit)
            gate_passed = bool(
                abs(float(initial_conservation["whole_cell_lithium_residual_mol"])) < LI_CLOSURE_LIMIT_MOL
                and float(initial_conservation["raw_pore_volume_residual_m3"]) == 0.0
                and (ode_passed is True if accumulator_enabled else True)
            )
            gate = {
                "rpt_cycle": rpt_cycle,
                "batch_index": int(plan_batch["batch_index"]),
                "branch": branch,
                "whole_cell_lithium_residual_mol": initial_conservation[
                    "whole_cell_lithium_residual_mol"
                ],
                "per_pool_flux_residuals_mol": ode_residuals,
                "posthoc_per_pool_flux_residuals_mol": flux_closure.get(
                    "all_strict_lithium_residuals_mol"
                ),
                "per_pool_flux_closure_is_diagnostic": not accumulator_enabled,
                "model_internal_flux_audit": ode_audit,
                "raw_pore_volume_residual_m3": initial_conservation[
                    "raw_pore_volume_residual_m3"
                ],
                "passed": gate_passed,
            }
            raw.setdefault("conservation_rows", []).append(gate)
        except Exception as error:
            gate = {
                "rpt_cycle": rpt_cycle,
                "batch_index": int(plan_batch.get("batch_index", -1)),
                "branch": branch,
                "passed": False,
                "error": f"{type(error).__name__}: {error}",
            }
            raw.setdefault("conservation_rows", []).append(gate)
        boundary, handoff = rebuild_boundary_and_handoff(coupled_record)
        current_boundary[0] = boundary
        current_handoff[0] = handoff
        current_mechanical_lam[0] = float(batch["mechanical_lam_increment_mol"])
        step_seconds = math.fsum(
            float(step["end_time_s"]) - float(step["start_time_s"])
            for step in solved.get("step_results", [])
        )
        batch_start = engine.model_time_s + elapsed
        solution = solved.get("continuation_solution")
        if solution is not None:
            records, traces, _integrals = _wave1b_step_records(
                solution=solution,
                cycle_number=rpt_cycle,
                protocol_code=str(plan_batch.get("history_code", "DMMHD")),
                branch=branch,
                thermal_config=thermal_config,
                parameter_values=engine.parameter_values,
                accessible_fraction=float(engine.boundary.accessible_fraction),
                model_time_offset_s=batch_start,
                include_trace=trace_batches and plan_batch.get("kind") == "full_discharge",
            )
            for row in records:
                row["rpt_cycle"] = rpt_cycle
                row["batch_index"] = int(plan_batch["batch_index"])
                row["rpt_batch_kind"] = str(plan_batch["kind"])
            for row in traces:
                row["rpt_cycle"] = rpt_cycle
                row["batch_index"] = int(plan_batch["batch_index"])
                row["rpt_batch_kind"] = str(plan_batch["kind"])
            raw["step_flux_rows"].extend(records)
            raw["time_traces"].extend(traces)
        raw["rpt_batch_rows"].append({
            "rpt_cycle": rpt_cycle,
            "branch": branch,
            "batch_index": int(plan_batch["batch_index"]),
            "kind": str(plan_batch["kind"]),
            "mode_c_rate": float(plan_batch["mode_c_rate"]),
            "completed_step_count": len(solved.get("step_results", [])),
            "status": solved.get("status"),
            "whole_cell_lithium_balance_residual_mol": solved.get(
                "whole_cell_lithium_balance_residual_mol"
            ),
        })
        elapsed += step_seconds

    rpt = run_nominal_rpt(
        rpt_cycle=rpt_cycle,
        reference=reference,
        starting_solution=engine.state,
        starting_state_provenance=dict(engine.state_provenance),
        boundary=engine.boundary,
        handoff=engine._pending_handoff,
        mechanical_lam_increment_mol=engine.mechanical_lam_increment_mol,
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
        thermal_config=thermal_config,
        flux_diagnostic_accumulators=thermal_config is not None,
        incoming_protocol_mode=incoming_mode,
        counterfactual_action_history=(
            list(engine._counterfactual_action_history)
            if incoming_mode == "counterfactual_cccv" else None
        ),
        on_accepted_batch=collect_batch,
    )
    if rpt.get("status") != "completed" or rpt.get("full_rpt_protocol_complete") is not True:
        raw["failures"].append({
            "stage": "full_rpt",
            "rpt_cycle": rpt_cycle,
            "branch": branch,
            "status": rpt.get("status"),
            "completed_batch_count": rpt.get("accepted_batch_count"),
            "completed_step_count": rpt.get("completed_step_count"),
            "failure_message": rpt.get("failure_message"),
            "failure_traceback": rpt.get("failure_traceback"),
        })
        return {"status": rpt.get("status", "failed"), "rpt": rpt}
    if rpt.get("completed_step_count") != 144 or rpt.get("accepted_batch_count") != 38:
        raw["failures"].append({
            "stage": "full_rpt_fixed_denominator_gate",
            "rpt_cycle": rpt_cycle,
            "branch": branch,
            "completed_step_count": rpt.get("completed_step_count"),
            "accepted_batch_count": rpt.get("accepted_batch_count"),
            "expected_step_count": 144,
            "expected_batch_count": 38,
        })
        return {"status": "rpt_fixed_denominator_failed", "rpt": rpt}
    rpt_gates = [
        row for row in raw.get("conservation_rows", [])
        if row.get("rpt_cycle") == rpt_cycle and row.get("branch") == branch
    ]
    if len(rpt_gates) != 38 or any(row.get("passed") is not True for row in rpt_gates):
        raw["failures"].append({
            "stage": "rpt_batch_conservation_gate",
            "rpt_cycle": rpt_cycle,
            "branch": branch,
            "expected_batch_count": 38,
            "valid_gate_count": sum(row.get("passed") is True for row in rpt_gates),
            "recorded_gate_count": len(rpt_gates),
        })
        return {"status": "rpt_conservation_gate_failed", "rpt": rpt}
    model_time = float(rpt.get("completed_model_time_s", 0.0))
    engine._model_time_s += model_time
    engine._state = rpt["continuation_solution"]
    engine._state_provenance = dict(rpt["continuation_state_provenance"])
    engine.boundary = rpt["final_boundary"]
    engine._pending_handoff = rpt["final_handoff"]
    engine.mechanical_lam_increment_mol = float(rpt["mechanical_lam_increment_mol"])
    engine._terminal = False

    capacity_record = rpt.get("capacity_observation_record") or {}
    discharge_steps = (capacity_record.get("forward") or {}).get("step_results", [])
    qv_error = None
    if discharge_steps:
        from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps

        q_sim, capacity_error_mah, qv_rmse_v = _interpolate_model_qv(
            discharge_steps, observed_qv
        )
        model_q_ah, model_voltage_v, _model_curve_record = concatenate_cc_cv_discharge_steps(
            discharge_steps
        )
        model_q_ah = np.asarray(model_q_ah, dtype=np.float64).reshape(-1)
        model_voltage_v = np.asarray(model_voltage_v, dtype=np.float64).reshape(-1)
        if model_q_ah.shape != model_voltage_v.shape or not np.isfinite(model_q_ah).all() or not np.isfinite(model_voltage_v).all():
            raise ValueError(f"RPT{rpt_cycle} simulated Q-V curve is malformed")
        for point_index, (q_value, voltage_value) in enumerate(zip(model_q_ah, model_voltage_v, strict=True)):
            raw["simulated_rpt_qv_rows"].append({
                "rpt_cycle": rpt_cycle,
                "branch": branch,
                "point_index": point_index,
                "q_ah": float(q_value - model_q_ah[0]),
                "voltage_v": float(voltage_value),
                "data_role": "simulated_native_RPT_QV",
            })
        qv_error = {
            "simulated_capacity_ah": q_sim,
            "observed_capacity_ah": float(observed_qv[-1, 0]) * 3.5,
            "capacity_error_mah": capacity_error_mah,
            "qv_rmse_v": qv_rmse_v,
            "full_measured_capacity_covered": bool(q_sim >= float(observed_qv[-1, 0]) * 3.5),
        }
        raw["error_rows"].append({
            "rpt_cycle": rpt_cycle,
            "branch": branch,
            **qv_error,
        })
    discharge_capacity = _wave1b_discharge_capacity(discharge_steps) if discharge_steps else None
    raw["cc_cv_rows"].append({
        "rpt_cycle": rpt_cycle,
        "branch": branch,
        "rate_c": 0.1,
        "q_cc_ah": None if discharge_capacity is None else discharge_capacity["q_cc_ah"],
        "q_cv_ah": None if discharge_capacity is None else discharge_capacity["q_cv_ah"],
        "q_total_ah": None if discharge_capacity is None else discharge_capacity["q_total_ah"],
        "status": "completed" if discharge_capacity is not None else "missing_discharge_record",
    })
    raw["rpt_recovery_rows"].append({
        "rpt_cycle": rpt_cycle,
        "branch": branch,
        "q_0p1c_ah": None if discharge_capacity is None else discharge_capacity["q_total_ah"],
        "q_1c_ah": None,
        "j_mAh": None,
        "g_mAh": None,
        "duration_s": model_time,
        "full_rpt_protocol_complete": True,
        "qv_error": qv_error,
    })
    branch_cumulative = dict(
        raw["cumulative_by_branch"].get(branch)
        or raw["cumulative_by_branch"].get("nominal_primary")
        or {"deposition_mol": 0.0, "stripping_mol": 0.0, "dead_conversion_mol": 0.0}
    )
    rpt_step_rows = [
        row for row in raw["step_flux_rows"]
        if row.get("rpt_cycle") == rpt_cycle and row.get("branch") == branch
    ]
    for key, step_key in (
        ("deposition_mol", "deposition_mol"),
        ("stripping_mol", "stripping_mol"),
        ("dead_conversion_mol", "dead_lithium_conversion_mol"),
    ):
        branch_cumulative[key] = float(branch_cumulative.get(key, 0.0)) + math.fsum(
            float(row.get(step_key) or 0.0) for row in rpt_step_rows
        )
    raw["cumulative_by_branch"][branch] = branch_cumulative
    final_inventory = _wave1b_record_end_inventory(engine)
    raw["lithium_flux_rows"].append({
        "cycle": int(rpt_cycle),
        "rpt_cycle": int(rpt_cycle),
        "branch": branch,
        "time_s": engine.model_time_s,
        "reversible_plated_li_mol": final_inventory["plated_li_mol_end"],
        "dead_li_mol": final_inventory["dead_li_mol_end"],
        **branch_cumulative,
    })
    return {"status": "completed", "rpt": rpt, "model_time_s": model_time}


def _wave1b_run_isolated_probe(
    *,
    engine,
    cycle_number: int,
    branch: str,
    probe_label: str,
    thermal_config: Mapping[str, Any] | None,
    initial_temperature_k: float | None = None,
) -> dict[str, Any]:
    from copy import deepcopy
    import pybamm
    from cccv_simulation.rpt_protocol import rpt_mode_list
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    mode = next(item for item in rpt_mode_list() if float(item["charge_c_rate"]) == 0.1)
    specs = [
        dict(step)
        for group in ("full_charge_steps", "full_discharge_steps")
        for step in mode[group]
    ]
    for step in specs:
        step["termination_kind"] = "event"
    probe_engine = engine.fork()
    source_solution = engine.state
    if initial_temperature_k is not None:
        if thermal_config is None:
            raise ValueError("ambient temperature remapping requires a lumped thermal arm")
        from cccv_simulation.wetted_domain_forward import (
            ACCESSIBLE_DOMAIN_INPUT,
            _remap_solution_to_discretised_y0_with_thermal_state,
        )

        runner = probe_engine._make_forward()
        target_y, mapping = _remap_solution_to_discretised_y0_with_thermal_state(
            source_solution,
            runner.model,
            electrolyte_multiplier=1.0,
            inputs={ACCESSIBLE_DOMAIN_INPUT: float(probe_engine.boundary.accessible_fraction)},
            initial_temperature_k=float(initial_temperature_k),
        )
        from cccv_simulation.wetted_domain_forward import _thermal_state_identity

        thermal_identity = _thermal_state_identity(runner.model)
        source_state = np.asarray(
            source_solution.last_state.y, dtype=np.float64
        )
        source_state = source_state[:, -1] if source_state.ndim > 1 else source_state.reshape(-1)
        target_y = np.asarray(target_y, dtype=np.float64).reshape(-1)
        thermal_indices = set(int(index) for index in thermal_identity["state_indices"])
        if source_state.shape != target_y.shape or not thermal_indices:
            raise ValueError("temperature-only probe requires an unchanged native differential state layout")
        nonthermal_indices = [
            index for index in range(target_y.size) if index not in thermal_indices
        ]
        relative_nonthermal_difference = float(np.max(
            np.abs(target_y[nonthermal_indices] - source_state[nonthermal_indices])
            / (1.0 + np.abs(source_state[nonthermal_indices]))
        )) if nonthermal_indices else 0.0
        if relative_nonthermal_difference > 1e-12:
            raise ValueError(
                "ambient temperature probe changed a native state outside the named temperature field"
            )
        temperature_index = next(iter(thermal_indices))
        temperature_scale = float(thermal_identity["scale"])
        temperature_reference = float(thermal_identity["reference"])
        target_y[temperature_index] = (
            float(initial_temperature_k) - temperature_reference
        ) / temperature_scale
        mapping["ambient_temperature_override"] = {
            "temperature_state_index": temperature_index,
            "temperature_k": float(initial_temperature_k),
            "relative_non_temperature_state_max_difference": relative_nonthermal_difference,
            "only_named_temperature_state_changed": True,
        }
        t0 = float(np.asarray(source_solution.t, dtype=np.float64).reshape(-1)[-1])
        inputs = dict(source_solution.all_inputs[-1])
        inputs[ACCESSIBLE_DOMAIN_INPUT] = float(probe_engine.boundary.accessible_fraction)
        ambient_solution = pybamm.Solution(
            [np.asarray([t0], dtype=np.float64)],
            [target_y.reshape(-1, 1)],
            [runner.model],
            [inputs],
            check_solution=False,
        )
        probe_engine._state = ambient_solution
        probe_engine._step_runtime_cache = __import__(
            "cccv_simulation.step_runtime_cache", fromlist=["StepRuntimeCache"]
        ).StepRuntimeCache()
        initial_temperature = float(
            _solution_endpoint_value(
                ambient_solution.last_state,
                TEMPERATURE_VARIABLE,
                0,
            )
        )
        if not math.isclose(initial_temperature, initial_temperature_k, rel_tol=0, abs_tol=1e-8):
            raise RuntimeError("ambient probe state did not map to the requested physical temperature")
    else:
        runner = probe_engine._make_forward()
        mapping = None
        try:
            initial_temperature = _solution_endpoint_value(
                source_solution.last_state,
                TEMPERATURE_VARIABLE,
                -1,
            )
        except (KeyError, ValueError):
            if thermal_config is not None:
                raise
            initial_temperature = REFERENCE_TEMPERATURE_K
    before = engine._snapshot()
    provenance = dict(probe_engine.state_provenance)
    counterfactual = engine._is_counterfactual_branch()
    completion = {
        **provenance,
        "cell_id": CELL_ID,
        "completed_cycle": int(cycle_number),
        "completed_event": f"{probe_label}_isolated_0p1c_probe_complete",
        "state_kind": "pybamm_solution",
        "source": "issue38_track_a.same_state_temperature_probe",
        "diagnostic_only": True,
        "production_continuation_eligible": False,
        "is_counterfactual": bool(counterfactual),
        "protocol_mode": "counterfactual_cccv" if counterfactual else "nominal_cccv",
    }
    coupled = _run_coupled_boundary_cycle(
        runner,
        cycle_number=int(cycle_number),
        rpt_cycle=int(cycle_number) if int(cycle_number) in (200, 300, 400, 500) else None,
        boundary=deepcopy(probe_engine.boundary),
        mechanical_lam_increment_mol=float(probe_engine.mechanical_lam_increment_mol),
        ec_partial_molar_volume_m3_mol=probe_engine.ec_partial_molar_volume_m3_mol,
        forward_call=lambda: runner._run(
            key=f"issue38_{probe_label}_{branch}_{int(cycle_number)}",
            phase="capacity_probe",
            cycle_number=int(cycle_number),
            protocol_code=str(provenance.get("protocol_code", "D")),
            specs=specs,
            starting_solution=probe_engine.state,
            starting_state_provenance=provenance,
            completion_provenance=completion,
        ),
    )
    if coupled.get("status") != "completed" or coupled.get("accepted_for_continuation") is not True:
        raise RuntimeError(
            f"{probe_label} isolated 0.1C probe failed: {coupled.get('status')} "
            f"{coupled.get('failure_message')}"
        )
    step_results = coupled["forward"].get("step_results", [])
    capacity = _wave1b_discharge_capacity(step_results)
    after = engine._snapshot()
    unchanged = bool(
        after.state is before.state
        and after.boundary is before.boundary
        and after.handoff is before.handoff
        and after.model_time_s == before.model_time_s
        and after.mechanical_lam_increment_mol == before.mechanical_lam_increment_mol
        and dict(after.provenance) == dict(before.provenance)
    )
    if not unchanged:
        raise RuntimeError("isolated temperature probe mutated the source state")
    conservation = _batch_initial_conservation(coupled, probe_engine._pending_handoff)
    if (
        abs(float(conservation["whole_cell_lithium_residual_mol"])) >= LI_CLOSURE_LIMIT_MOL
        or float(conservation["raw_pore_volume_residual_m3"]) != 0.0
    ):
        raise RuntimeError(f"{probe_label} isolated probe failed strict lithium/pore conservation")
    return {
        "status": "completed",
        "cycle": int(cycle_number),
        "branch": branch,
        "probe_label": probe_label,
        "temperature_k": initial_temperature,
        "initial_temperature_mapping": mapping,
        "native_temperature_k": _solution_endpoint_value(
            source_solution.last_state, TEMPERATURE_VARIABLE, -1
        ),
        "q_cc_ah": capacity["q_cc_ah"],
        "q_cv_ah": capacity["q_cv_ah"],
        "q_1c_ah": capacity["q_total_ah"],
        "state_identity_unchanged": unchanged,
        "conservation": conservation,
    }


def _wave1b_sham_trial(
    *,
    base_engine,
    code: str,
    branch: str,
    target_elapsed_s: float,
    target_neg_sto: float,
    trim_li_mol: float,
    iteration: int,
) -> dict[str, Any]:
    from cccv_simulation.round5_hd_contrast import _record_end_inventory
    from cccv_simulation.wetted_domain_forward import _run_coupled_boundary_cycle

    engine = base_engine.fork()
    start_inventory = _record_end_inventory(engine)
    start_neg_sto = float(start_inventory["neg_sto_end"])
    n_negative_max = float(
        _solution_endpoint_value(
            engine.state,
            "Total lithium in primary phase in negative electrode [mol]",
            -1,
        ) / start_neg_sto
    )
    current_a = 0.05 * 3.5
    duration_s = abs(float(trim_li_mol)) * FARADAY_C_MOL / current_a
    pure_rest = duration_s <= 1e-9
    direction = "none" if pure_rest else "charge" if trim_li_mol > 0 else "discharge"
    rest_s = float(target_elapsed_s) if pure_rest else float(target_elapsed_s) - duration_s
    if not math.isfinite(rest_s) or rest_s <= 0:
        raise ValueError("Wave 1B sham trim leaves no positive rest duration")
    action_history = list(engine._counterfactual_action_history)
    gates = []
    elapsed = 0.0

    def run_one(specs, suffix):
        nonlocal elapsed
        runner = engine._make_forward()
        provenance = dict(engine.state_provenance)
        completion = {
            **provenance,
            "cell_id": CELL_ID,
            "completed_cycle": 400,
            "completed_event": f"issue38_rpt400_{branch}_sham_{suffix}_complete",
            "state_kind": "pybamm_solution",
            "protocol_code": code,
            "protocol_mode": "counterfactual_cccv",
            "is_counterfactual": True,
            "upstream_protocol_mode": "counterfactual_cccv",
            "checkpoint_origin": "counterfactual_simulated",
            "nominal_history_matched": False,
            "counterfactual_action_history": action_history,
            "no_rpt_sham_control": True,
            "production_continuation_eligible": False,
            "source": "issue38_track_a.equal_time_equal_theta_sham",
        }
        coupled = _run_coupled_boundary_cycle(
            runner,
            cycle_number=400,
            rpt_cycle=400,
            boundary=engine.boundary,
            mechanical_lam_increment_mol=engine.mechanical_lam_increment_mol,
            ec_partial_molar_volume_m3_mol=engine.ec_partial_molar_volume_m3_mol,
            forward_call=lambda: runner._run(
                key=f"issue38_{branch}_sham_i{iteration}_{suffix}",
                phase="sham_conditioning",
                cycle_number=400,
                protocol_code=code,
                specs=specs,
                starting_solution=engine.state,
                starting_state_provenance=provenance,
                completion_provenance=completion,
            ),
        )
        if coupled.get("status") != "completed" or coupled.get("accepted_for_continuation") is not True:
            raise RuntimeError(
                f"Wave 1B sham {suffix} failed: {coupled.get('status')} "
                f"{coupled.get('failure_message')}"
            )
        step_rows = (coupled.get("forward") or {}).get("step_results", [])
        elapsed += math.fsum(
            float(row["end_time_s"]) - float(row["start_time_s"])
            for row in step_rows
        )
        conservation = _batch_initial_conservation(coupled, engine._pending_handoff)
        gates.append({
            "lithium_balance_residual_mol": conservation["whole_cell_lithium_residual_mol"],
            "pore_volume_residual_m3": conservation["raw_pore_volume_residual_m3"],
            "passed": bool(
                abs(conservation["whole_cell_lithium_residual_mol"]) < LI_CLOSURE_LIMIT_MOL
                and conservation["raw_pore_volume_residual_m3"] == 0.0
            ),
        })
        engine._state = coupled["forward"]["continuation_solution"]
        engine._state_provenance = dict(
            coupled["forward"]["continuation_state_provenance"]
        )
        transition = coupled["boundary_update"]
        (
            engine.boundary,
            engine._pending_handoff,
            engine.mechanical_lam_increment_mol,
            engine._state,
            engine._state_provenance,
        ) = _handoff_after_coupled_result(coupled)
        return coupled

    _ = run_one([{
        "phase": f"issue38_rpt400_{branch}_sham_rest",
        "control": "REST",
        "direction": "rest",
        "termination_kind": "duration",
        "duration_s": rest_s,
    }], "rest")
    rest_inventory = _record_end_inventory(engine)
    rest_delta_plated = float(rest_inventory["plated_li_mol_end"]) - float(
        start_inventory["plated_li_mol_end"]
    )
    if not pure_rest:
        run_one([{
            "phase": f"issue38_rpt400_{branch}_sham_trim_cc",
            "control": "CC",
            "direction": direction,
            "c_rate": 0.05,
            "nominal_current_a": current_a,
            "termination_kind": "duration",
            "duration_s": duration_s,
        }], "trim")
    end_inventory = _record_end_inventory(engine)
    time_residual = elapsed - float(target_elapsed_s)
    sto_residual = float(end_inventory["neg_sto_end"]) - float(target_neg_sto)
    return {
        "status": "matched" if abs(time_residual) <= 1e-3 and abs(sto_residual) <= 1e-5 else "unmatched",
        "iteration": iteration,
        "candidate_trim_li_mol": float(trim_li_mol),
        "gross_trim_li_mol": n_negative_max * (float(target_neg_sto) - start_neg_sto),
        "trim_direction": direction,
        "target_elapsed_s": float(target_elapsed_s),
        "actual_elapsed_s": elapsed,
        "time_residual_s": time_residual,
        "target_neg_sto": float(target_neg_sto),
        "actual_neg_sto": float(end_inventory["neg_sto_end"]),
        "neg_sto_residual": sto_residual,
        "start_plated_li_mol": float(start_inventory["plated_li_mol_end"]),
        "end_plated_li_mol": float(end_inventory["plated_li_mol_end"]),
        "delta_plated_li_mol": float(end_inventory["plated_li_mol_end"])
        - float(start_inventory["plated_li_mol_end"]),
        "actual_rest_delta_plated_li_mol": rest_delta_plated,
        "rest_duration_s": rest_s,
        "trim_duration_s": 0.0 if pure_rest else duration_s,
        "conservation_gates": gates,
        "conservation_passed": bool(gates) and all(item["passed"] for item in gates),
        "engine": engine,
    }


def _wave1b_calibrate_sham(
    *,
    base_engine,
    rpt_engine,
    branch: str,
    rpt_duration_s: float,
) -> dict[str, Any]:
    from cccv_simulation.round5_hd_contrast import calibrate_sham_trim
    from cccv_simulation.round5_hd_contrast import _record_end_inventory

    start_neg = float(_record_end_inventory(base_engine)["neg_sto_end"])
    n_negative_max = float(
        _solution_endpoint_value(
            base_engine.state,
            "Total lithium in primary phase in negative electrode [mol]",
            -1,
        ) / start_neg
    )
    target_neg = float(_record_end_inventory(rpt_engine)["neg_sto_end"])
    gross_trim = n_negative_max * (target_neg - start_neg)

    def evaluate(iteration: int, trim_li_mol: float) -> Mapping[str, Any]:
        return _wave1b_sham_trial(
            base_engine=base_engine,
            code=branch,
            branch=branch,
            target_elapsed_s=rpt_duration_s,
            target_neg_sto=target_neg,
            trim_li_mol=trim_li_mol,
            iteration=iteration,
        )

    calibrated = calibrate_sham_trim(
        gross_trim_li_mol=gross_trim,
        evaluator=evaluate,
    )
    selected = calibrated.get("selected")
    if selected is None:
        return {
            "status": "indeterminate",
            "calibration_status": calibrated.get("status"),
            "iterations": [
                {key: value for key, value in row.items() if key != "engine"}
                for row in calibrated.get("iterations", [])
            ],
            "selected": None,
            "match_gate": None,
            "conservation_passed": False,
            "engine": None,
        }
    selected_engine = selected.get("engine")
    summary = {
        key: value for key, value in selected.items() if key != "engine"
    }
    summary.update(
        status=calibrated.get("status"),
        calibration_status=calibrated.get("status"),
        iterations=[
            {key: value for key, value in row.items() if key != "engine"}
            for row in calibrated.get("iterations", [])
        ],
        selected_iteration=calibrated.get("selected_iteration"),
        match_gate={
            "time_matched": abs(float(selected["time_residual_s"])) <= 1e-3,
            "neg_sto_matched": abs(float(selected["neg_sto_residual"])) <= 1e-5,
            "passed": abs(float(selected["time_residual_s"])) <= 1e-3
            and abs(float(selected["neg_sto_residual"])) <= 1e-5,
        },
        engine=selected_engine,
    )
    return summary


def _wave1b_probe_pair(
    *,
    engine,
    cycle_number: int,
    branch: str,
    thermal_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    native = _wave1b_run_isolated_probe(
        engine=engine,
        cycle_number=cycle_number,
        branch=branch,
        probe_label=f"{branch}_native_temperature",
        thermal_config=thermal_config,
    )
    ambient = (
        native
        if thermal_config is None
        else _wave1b_run_isolated_probe(
            engine=engine,
            cycle_number=cycle_number,
            branch=branch,
            probe_label=f"{branch}_ambient_298p15k",
            thermal_config=thermal_config,
            initial_temperature_k=REFERENCE_TEMPERATURE_K,
        )
    )
    difference_mAh = (float(native["q_1c_ah"]) - float(ambient["q_1c_ah"])) * 1000.0
    return {
        "cycle": cycle_number,
        "branch": branch,
        "native_temperature_probe": native,
        "ambient_temperature_probe": ambient,
        "native_temperature_q1c_ah": native["q_1c_ah"],
        "ambient_temperature_q1c_ah": ambient["q_1c_ah"],
        "direct_temperature_effect_mAh": difference_mAh,
        "same_native_state_before_probe": True,
        "both_probes_state_identity_unchanged": bool(
            native.get("state_identity_unchanged") is True
            and ambient.get("state_identity_unchanged") is True
        ),
    }


def _wave1b_sham_capacity_probe(engine, *, cycle_number: int, branch: str, thermal_config):
    return _wave1b_run_isolated_probe(
        engine=engine,
        cycle_number=cycle_number,
        branch=f"{branch}_sham",
        probe_label=f"{branch}_sham_rpt400",
        thermal_config=thermal_config,
    )


def _wave1b_observed_shape_metrics(
    observed_capacity_ah: Mapping[int, float | None],
    simulated_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    observed = [observed_capacity_ah.get(cycle) for cycle in range(401, 501)]
    simulated_by_cycle = {int(row["cycle"]): float(row["q_1c_ah"]) for row in simulated_rows}
    simulated = [simulated_by_cycle.get(cycle) for cycle in range(401, 501)]
    missing_observed = [cycle for cycle, value in zip(range(401, 501), observed, strict=True) if value is None]
    missing_simulated = [cycle for cycle, value in zip(range(401, 501), simulated, strict=True) if value is None]
    if missing_observed or missing_simulated:
        return {
            "status": "incomplete",
            "fixed_cycle_denominator": 100,
            "observed_valid_count": 100 - len(missing_observed),
            "simulated_valid_count": 100 - len(missing_simulated),
            "missing_observed_cycles": missing_observed,
            "missing_simulated_cycles": missing_simulated,
            "no_values_imputed": True,
        }
    obs = np.asarray(observed, dtype=np.float64)
    sim = np.asarray(simulated, dtype=np.float64)
    residual = (sim - obs) * 1000.0
    cycle = np.arange(1.0, 101.0)
    coefficients = np.polyfit(cycle, sim * 1000.0, 2)
    obs_coefficients = np.polyfit(cycle, obs * 1000.0, 2)
    slope_10_50 = float(np.polyfit(cycle[9:50], (sim * 1000.0)[9:50], 1)[0])
    slope_50_100 = float(np.polyfit(cycle[49:100], (sim * 1000.0)[49:100], 1)[0])
    observed_slope_10_50 = float(np.polyfit(cycle[9:50], (obs * 1000.0)[9:50], 1)[0])
    observed_slope_50_100 = float(np.polyfit(cycle[49:100], (obs * 1000.0)[49:100], 1)[0])
    return {
        "status": "completed",
        "fixed_cycle_denominator": 100,
        "observed_valid_count": 100,
        "simulated_valid_count": 100,
        "raw_q1_minus_q10_mAh": float((sim[0] - sim[9]) * 1000.0),
        "observed_raw_q1_minus_q10_mAh": float((obs[0] - obs[9]) * 1000.0),
        "wave_frozen_e10_mAh": float(((sim[0] - sim[10]) - (10.0 / 99.0) * (sim[0] - sim[-1])) * 1000.0),
        "observed_wave_frozen_e10_mAh": float(((obs[0] - obs[10]) - (10.0 / 99.0) * (obs[0] - obs[-1])) * 1000.0),
        "slope_10_50_mAh_per_cycle": slope_10_50,
        "observed_slope_10_50_mAh_per_cycle": observed_slope_10_50,
        "slope_50_100_mAh_per_cycle": slope_50_100,
        "observed_slope_50_100_mAh_per_cycle": observed_slope_50_100,
        "curvature_mAh_per_cycle2": float(2.0 * coefficients[0]),
        "observed_curvature_mAh_per_cycle2": float(2.0 * obs_coefficients[0]),
        "unshifted_1c_rmse_mAh": float(np.sqrt(np.mean(residual**2))),
        "unshifted_1c_mae_mAh": float(np.mean(np.abs(residual))),
        "unshifted_1c_signed_bias_mAh": float(np.mean(residual)),
        "simulated_q1_q10_q100_ah": [float(sim[0]), float(sim[9]), float(sim[-1])],
        "observed_q1_q10_q100_ah": [float(obs[0]), float(obs[9]), float(obs[-1])],
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _wave1b_load_parent(*, source_dir: Path):
    summary_path = source_dir / "1a2_summary.json"
    metadata_path = source_dir / "cell8_rpt100_checkpoint.json"
    state_path = source_dir / "cell8_rpt100_isothermal_anchor.pkl"
    if not all(path.is_file() and path.stat().st_size > 0 for path in (summary_path, metadata_path, state_path)):
        raise FileNotFoundError("Wave 1B requires the complete Wave 1A-2 output and RPT100 parent checkpoint")
    summary = load_json_object(summary_path)
    if summary.get("all_wave1a_gates_passed") is not True:
        raise RuntimeError("Wave 1A-2 gates did not pass; Wave 1B remains blocked")
    metadata = load_json_object(metadata_path)
    if (
        metadata.get("contract_digest") != CONTRACT_DIGEST
        or metadata.get("run_id") != RUN_ID
        or metadata.get("cell_id") != CELL_ID
        or metadata.get("rpt_cycle") != RPT_CYCLE
        or metadata.get("thermal_mode") != "isothermal"
        or metadata.get("material_volume_porosity_candidate") is not True
    ):
        raise ValueError("Wave 1A-2 RPT100 parent checkpoint has incompatible identity")
    return summary, metadata, _load_solution_pickle(state_path), state_path


def _wave1b_assign_lifetime_history(
    source_provenance: Mapping[str, Any],
    *,
    history_code: str,
) -> dict[str, Any]:
    """Keep the RPT100 schedule code while assigning the Wave 1B life history."""
    provenance = dict(source_provenance)
    if provenance.get("protocol_code") != "DMMMM":
        raise ValueError("Wave 1B RPT100 parent must retain its registered DMMMM RPT schedule")
    if (
        provenance.get("completed_event") != "rpt100_two_mode_protocol_complete"
        or provenance.get("rpt_cycle") != RPT_CYCLE
        or provenance.get("completed_cycle") != RPT_CYCLE
        or provenance.get("full_rpt_protocol_complete") is not True
        or provenance.get("completed_mode_rates") != [0.1, 0.5]
        or provenance.get("next_m_cycle") != RPT_CYCLE + 1
        or provenance.get("scope") != "conditioned_rpt100_tail"
        or provenance.get("conditioned_prefix_not_simulated") is not True
        or provenance.get("source_matched") is not False
        or provenance.get("completed_step_count") != 74
        or provenance.get("expected_step_count") != 74
        or provenance.get("completed_batch_count") != 20
        or provenance.get("expected_batch_count") != 20
    ):
        raise ValueError("Wave 1B RPT100 parent provenance does not identify the accepted two-mode anchor")
    reference_id = provenance.get("reference_id")
    if not isinstance(reference_id, str) or not reference_id.strip():
        raise ValueError("Wave 1B RPT100 parent provenance requires a registered reference id")
    if history_code != "DMMHD":
        raise ValueError("Wave 1B lifetime history must remain the registered cell_8 DMMHD")
    provenance["rpt_state_protocol_code"] = provenance["protocol_code"]
    provenance["protocol_code"] = history_code
    provenance["assigned_history_code"] = history_code
    provenance["history_assignment_source"] = "issue38_track_a.wave1b_contract"
    return provenance


def _wave1b_prepare_arm(
    *,
    arm: str,
    parent_metadata: Mapping[str, Any],
    parent_solution,
    parent_state_path: Path,
    source_dir: Path,
    data_root: Path,
    solver_config: Mapping[str, Any],
    base_config: Mapping[str, Any],
    domain_config: Mapping[str, Any],
    prior_config: Mapping[str, Any],
    prior_specs: Sequence[Any],
):
    is_p1 = arm.endswith("P1")
    is_lumped = arm.startswith("lumped_")
    candidate_coords = tuple(
        float(value) for value in parent_metadata["candidate"]["sampling_coordinates_11d"]
    )
    p0 = tuple(float(value) for value in parent_metadata["candidate"]["seven_d_p0_log10"])
    seven_d = p1_plating_perturbation(p0, prior_specs=prior_specs) if is_p1 else p0
    if not math.isclose(p0[P1_AXIS_INDEX], -10.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Wave 1B requires the frozen P0 log10(k_Li) mode of -10.0")
    if is_p1 and not math.isclose(
        seven_d[P1_AXIS_INDEX], -8.60206, rel_tol=0.0, abs_tol=1e-8
    ):
        raise ValueError("Wave 1B P1 log10(k_Li) must equal the frozen -8.60206 perturbation")
    candidate, _physical, _mechanism, _reservoir = _candidate_parameter_bundle(
        coordinates=candidate_coords,
        prior_config=prior_config,
        mech_config=base_config,
        p0_log10=seven_d,
    )
    boundary, handoff = _restore_boundary(parent_metadata)
    source_provenance = dict(parent_metadata["continuation_state_provenance"])
    provenance = _wave1b_assign_lifetime_history(
        source_provenance,
        history_code="DMMHD",
    )
    thermal_config = lumped_thermal_config() if is_lumped else None
    engine = _wave1b_new_engine(
        candidate=candidate,
        parent_solution=parent_solution,
        boundary=boundary,
        handoff=handoff,
        mechanical_lam_increment_mol=float(parent_metadata["mechanical_lam_increment_mol"]),
        state_provenance=provenance,
        model_time_s=float(np.asarray(parent_solution.t, dtype=np.float64).reshape(-1)[-1]),
        solver_config=solver_config,
        domain_config=domain_config,
        thermal_config=thermal_config,
    )
    return engine, candidate_coords, seven_d, thermal_config, source_provenance, provenance


def _wave1b_build_analysis(
    *,
    arm: str,
    raw: dict[str, Any],
    observations: Mapping[str, Any],
    metrics_by_branch: Mapping[str, Mapping[str, Any]],
    thermal_config: Mapping[str, Any] | None,
) -> None:
    observed = observations["observed_cycle_capacity_ah"]
    observed_h_to_d = None
    if observed.get(400) is not None and observed.get(401) is not None:
        observed_h_to_d = float(observed[401] - observed[400]) * 1000.0
    raw["observed_h_to_d_j_mAh"] = observed_h_to_d
    raw["observed_h_to_d_reference_mAh"] = 55.072
    raw["observed_h_to_d_reference_difference_mAh"] = (
        None if observed_h_to_d is None else observed_h_to_d - 55.072
    )
    recovery: dict[str, Any] = {}
    for branch in ("H", "D"):
        rpt = metrics_by_branch.get(f"{branch}_rpt", {})
        sham = metrics_by_branch.get(f"{branch}_sham", {})
        cycle400 = metrics_by_branch.get(f"{branch}_cycle400", {})
        cycle401 = metrics_by_branch.get(f"{branch}_cycle401", {})
        q400 = cycle400.get("q_1c_ah")
        q401 = cycle401.get("q_1c_ah")
        q01_rpt = rpt.get("q_0p1c_ah")
        q01_rpt_probe = rpt.get("q_0p1c_probe_ah")
        q01_sham = sham.get("q_0p1c_probe_ah")
        j_rpt = None if q400 is None or q401 is None else (float(q401) - float(q400)) * 1000.0
        j_sham = None if q400 is None else (
            None if q01_sham is None else (float(q01_sham) - float(q400)) * 1000.0
        )
        g_rpt = None if q401 is None or q01_rpt is None else (float(q401) - float(q01_rpt)) * 1000.0
        g_sham = None if q01_sham is None or q400 is None else (float(q01_sham) - float(q400)) * 1000.0
        recovery[branch] = {
            "J_rpt_mAh": j_rpt,
            "J_sham_probe_mAh": j_sham,
            "G_rpt_vs_0p1c_mAh": g_rpt,
            "G_sham_probe_vs_cycle400_1c_mAh": g_sham,
            "G_rpt_minus_sham_0p1c_probe_mAh": (
                None if q01_rpt_probe is None or q01_sham is None
                else (float(q01_rpt_probe) - float(q01_sham)) * 1000.0
            ),
            "RPT_minus_sham_0p1c_probe_mAh": (
                None if q01_rpt_probe is None or q01_sham is None
                else (float(q01_rpt_probe) - float(q01_sham)) * 1000.0
            ),
        }
    h_j = recovery["H"]["J_rpt_mAh"]
    d_j = recovery["D"]["J_rpt_mAh"]
    dd_j = None if h_j is None or d_j is None else float(h_j) - float(d_j)
    h_g = recovery["H"]["G_rpt_vs_0p1c_mAh"]
    d_g = recovery["D"]["G_rpt_vs_0p1c_mAh"]
    h_rpt_sham_g = recovery["H"]["G_rpt_minus_sham_0p1c_probe_mAh"]
    d_rpt_sham_g = recovery["D"]["G_rpt_minus_sham_0p1c_probe_mAh"]
    raw["interaction_rows"].append({
        "arm": arm,
        "J_H_to_D_mAh": h_j,
        "J_D_to_D_mAh": d_j,
        "dd_J_H_minus_D_mAh": dd_j,
        "dd_j_mAh": dd_j,
        "G_H_rpt_mAh": h_g,
        "G_D_rpt_mAh": d_g,
        "dd_G_H_minus_D_mAh": None if h_g is None or d_g is None else h_g - d_g,
        "G_H_rpt_minus_sham_0p1c_mAh": h_rpt_sham_g,
        "G_D_rpt_minus_sham_0p1c_mAh": d_rpt_sham_g,
        "dd_G_rpt_sham_H_minus_D_mAh": (
            None if h_rpt_sham_g is None or d_rpt_sham_g is None
            else h_rpt_sham_g - d_rpt_sham_g
        ),
        "observed_h_to_d_j_mAh": observed_h_to_d,
        "observed_reference_h_to_d_j_mAh": 55.072,
        "dd_J_minus_observed_h_to_d_mAh": (
            None if dd_j is None or observed_h_to_d is None else dd_j - observed_h_to_d
        ),
        "j_definition": "Q1C(D401 after full RPT400) minus Q1C(cycle 400 before RPT), H or D treatment branch",
        "g_definition": "Q1C(D401 after RPT400) minus the completed RPT400 0.1C discharge capacity",
        "parameter_truth_available": False,
        "verdict_emitted": False,
    })
    for branch in ("H_rpt", "D_rpt"):
        row = next(
            (item for item in raw["rpt_recovery_rows"] if item.get("branch") == branch and item.get("rpt_cycle") == 400),
            None,
        )
        if row is not None:
            q401 = metrics_by_branch.get(branch, {}).get("q_1c_ah")
            if q401 is not None:
                row["q_1c_ah"] = float(q401)
                row["j_mAh"] = recovery[branch[0]]["J_rpt_mAh"]
                row["g_mAh"] = recovery[branch[0]]["G_rpt_vs_0p1c_mAh"]
    primary_trajectory = [
        row for row in raw["cycle_capacity_rows"] if 401 <= int(row["cycle"]) <= 500
    ]
    shape = _wave1b_observed_shape_metrics(observed, primary_trajectory)
    raw["trajectory_shape_comparison"] = shape
    raw["recovery_analysis"] = {
        "by_action_branch": recovery,
        "dd_J_H_minus_D_mAh": dd_j,
        "thermal_time_constant_s": (
            None if thermal_config is None else float(
                thermal_config["cell_heat_capacity_j_k"]
                / (
                    thermal_config["heat_transfer_coefficient_w_m2_k"]
                    * thermal_config["cooling_area_m2"]
                )
            )
        ),
        "thermal_time_constant_formula": "tau=C_cell/(h*A)=42.1/(28*0.00418) s",
        "observed_cycles_401_to_410_s": {
            str(cycle): observed.get(cycle) for cycle in range(401, 411)
        },
        "early_recovery_cycle_capacity_rows": [
            row for row in raw["cycle_capacity_rows"] if 401 <= int(row["cycle"]) <= 410
        ],
        "temperature_probes": list(raw["probe_rows"]),
        "sham_match_rows": list(raw["sham_rows"]),
        "post_rpt_shape_comparison": shape,
        "quality_flags": dict(QUALITY_FLAGS),
    }
    mechanism_by_branch = {}
    for branch in ("H", "D"):
        allowed_branches = {
            f"{branch}_381_400",
            f"{branch}_rpt",
            f"{branch}_rpt_H_to_D",
        }
        rows = [row for row in raw["step_flux_rows"] if row.get("branch") in allowed_branches]
        deposition = math.fsum(float(row.get("deposition_mol", 0.0)) for row in rows)
        stripping = math.fsum(float(row.get("stripping_mol", 0.0)) for row in rows)
        dead = math.fsum(float(row.get("dead_lithium_conversion_mol", 0.0)) for row in rows)
        net_reversible_return = stripping - deposition
        mechanism_by_branch[branch] = {
            "deposition_mol": deposition,
            "stripping_mol": stripping,
            "dead_lithium_conversion_mol": dead,
            "net_reversible_return_mol": net_reversible_return,
            "net_reversible_return_capacity_equivalent_mAh": (
                net_reversible_return * FARADAY_C_MOL / 3.6
            ),
            "separation": "integrated reversible plated-Li inventory transfer; capacity residual also contains polarization and cutoff effects",
        }
    benchmark_metrics = {}
    for reference_mol in BENCHMARK_REVERSIBLE_PLATED_LI_MOL:
        benchmark_metrics[str(reference_mol)] = {
            "benchmark_reversible_plated_li_mol": reference_mol,
            "benchmark_capacity_equivalent_mAh": reference_mol * FARADAY_C_MOL / 3.6,
            "by_action_branch": {
                code: {
                    **mechanism_by_branch[code],
                    "net_return_minus_benchmark_mol": (
                        mechanism_by_branch[code]["net_reversible_return_mol"] - reference_mol
                    ),
                    "net_return_to_benchmark_ratio": (
                        mechanism_by_branch[code]["net_reversible_return_mol"] / reference_mol
                    ),
                }
                for code in ("H", "D")
            },
        }
    raw["mechanism_analysis"] = {
        "directional_integrals_by_action_branch": mechanism_by_branch,
        "reversible_plated_lithium_benchmarks": benchmark_metrics,
        "cutoff_and_polarization_probes": [
            row for row in raw["probe_rows"]
            if "direct_temperature_effect_mAh" in row
        ],
        "RPT_vs_sham_probe_capacity_rows": [
            row for row in raw["probe_rows"] if row.get("rpt_or_sham") in {"RPT", "Sham"}
        ],
        "no_parameter_truth_or_mechanism_verdict": True,
    }
    tau_s = raw.get("thermal_time_constant_s")
    primary_d_cycles = [
        row for row in raw["cycle_capacity_rows"] if 401 <= int(row["cycle"]) <= 410
    ]
    rpt400_time = max((
        float(row["time_s"]) for row in raw["lithium_flux_rows"]
        if row.get("branch") == "H_rpt" and row.get("cycle") == 400
    ), default=None)
    cycle_time_scale = []
    if tau_s and rpt400_time is not None:
        for count in (1, 4, 7, 10):
            if len(primary_d_cycles) >= count:
                elapsed_s = float(primary_d_cycles[count - 1]["model_time_s"]) - rpt400_time
                cycle_time_scale.append({
                    "completed_D_cycles": count,
                    "elapsed_s": elapsed_s,
                    "thermal_tau_s": tau_s,
                    "elapsed_in_thermal_time_constants": elapsed_s / float(tau_s),
                })
    raw["recovery_analysis"]["thermal_relaxation_timescale"] = {
        "tau_s": tau_s,
        "tau_formula": "C_cell/(h*A)",
        "D_cycles_after_RPT400": cycle_time_scale,
        "post_RPT400_temperature_steps": [
            row for row in raw["step_flux_rows"]
            if row.get("branch") == "H_rpt" and 401 <= int(row.get("cycle", -1)) <= 410
        ],
        "interpretation_scope": "time-scale comparison only; direct temperature effects are measured by same-state native-temperature and 298.15 K probes",
    }


def run_wave1b_arm(
    *,
    data_root: str | Path,
    source_dir: str | Path,
    output_dir: str | Path,
    arm: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Run one paired isothermal/lumped × P0/P1 Wave 1B experiment arm."""
    if arm not in WAVE1B_ARM_NAMES:
        raise ValueError(f"arm must be one of {WAVE1B_ARM_NAMES}")
    data_root_path = Path(data_root).expanduser().resolve(strict=True)
    source = Path(source_dir).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    data_dir = output / "data"
    checkpoint_dir = output / "checkpoints" / arm
    data_dir.mkdir(parents=True, exist_ok=True)
    target_path = data_dir / f"arm_{arm}.json"
    progress_path = checkpoint_dir / "progress.json"
    previous_attempt = None
    if target_path.exists():
        if not resume:
            raise FileExistsError(f"refusing to overwrite Wave 1B arm output: {target_path}")
        previous_attempt = load_json_object(target_path)
        if previous_attempt.get("status") == "completed":
            raise FileExistsError(f"completed Wave 1B arm output cannot be resumed: {target_path}")
    _wave1a2, parent_metadata, parent_solution, parent_state_path = _wave1b_load_parent(
        source_dir=source
    )
    root = Path(__file__).resolve().parents[2]
    simulation_config, base_config, domain_config, prior_config = _load_runtime_configs(root)
    solver_config = simulation_config["solver"]
    prior_specs = __import__(
        "identification_7d.prior", fromlist=["load_li2025_7d_prior"]
    ).load_li2025_7d_prior(root / "configs/internal/joule_mj1_7d_prior_margins.json")
    observations = load_cell8_wave1b_observations(data_root_path)
    reference = load_cell8_fresh_reference(data_root_path, protocol_code="DMMHD")
    (
        engine,
        coordinates,
        seven_d,
        thermal_config,
        source_provenance,
        provenance,
    ) = _wave1b_prepare_arm(
        arm=arm,
        parent_metadata=parent_metadata,
        parent_solution=parent_solution,
        parent_state_path=parent_state_path,
        source_dir=source,
        data_root=data_root_path,
        solver_config=solver_config,
        base_config=base_config,
        domain_config=domain_config,
        prior_config=prior_config,
        prior_specs=prior_specs,
    )
    context_key = engine._make_forward().runtime_context_key()
    raw: dict[str, Any] = {
        "schema_version": 1,
        "arm": arm,
        "cell_id": CELL_ID,
        "history_code": "DMMHD",
        "simulation_role": "paired native counterfactual simulation, not an observation or parameter truth",
        "source_rpt100_checkpoint": str(parent_state_path),
        "source_1a2_summary": str(source / "1a2_summary.json"),
        "source_rpt100_continuation_state_provenance": source_provenance,
        "assigned_lifetime_history_code": provenance["assigned_history_code"],
        "rpt_state_protocol_code": provenance["rpt_state_protocol_code"],
        "history_assignment_source": provenance["history_assignment_source"],
        "sampling_coordinates_11d": list(coordinates),
        "seven_d_log10": list(seven_d),
        "seven_d_branch": "P1 changes only log10(k_Li) to the registered upper bound" if arm.endswith("P1") else "P0 Li2025 prior mode",
        "thermal_config": thermal_config,
        "thermal_context_key": context_key,
        "thermal_time_constant_s": None if thermal_config is None else float(
            thermal_config["cell_heat_capacity_j_k"]
            / (thermal_config["heat_transfer_coefficient_w_m2_k"] * thermal_config["cooling_area_m2"])
        ),
        "current_collector_thickness_m": [0.0, 0.0],
        "wetted_area_weighting_applied_once": True,
        "quality_flags": dict(QUALITY_FLAGS),
        "provenance": {
            **observations["provenance"],
            "protocol_history": observations["history_code"],
            "observed_cycle_capacity_source": observations["retention_source_path"],
            "observed_cycle_capacity_protocol": observations["retention_capacity_protocol"],
        },
        "cycle_capacity_rows": [],
        "branch_cycle_capacity_rows": [],
        "observed_cycle_capacity_rows": [
            {"cycle": cycle, "q_1c_ah": value, "source": "Retention.csv", "cell_id": CELL_ID}
            for cycle, value in sorted(observations["observed_cycle_capacity_ah"].items())
        ],
        "observed_rpt_qv_rows": [],
        "simulated_rpt_qv_rows": [],
        "lithium_flux_rows": [],
        "step_flux_rows": [],
        "time_traces": [],
        "cc_cv_rows": [],
        "rpt_batch_rows": [],
        "conservation_rows": [],
        "rpt_recovery_rows": [],
        "interaction_rows": [],
        "error_rows": [],
        "probe_rows": [],
        "sham_rows": [],
        "q1_q10_rows": [],
        "failures": [],
        "cumulative_by_branch": {},
        "cumulative_deposition_mol": 0.0,
        "cumulative_stripping_mol": 0.0,
        "cumulative_dead_conversion_mol": 0.0,
        "branch_metrics": {},
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "exact_waveform_match": False,
    }
    if progress_path.is_file():
        if not resume:
            raise FileExistsError(
                f"partial Wave 1B artifacts exist for {arm}; pass --resume to continue from a native checkpoint"
            )
        previous = load_json_object(progress_path)
        if (
            previous.get("arm") != arm
            or previous.get("source_rpt100_checkpoint") != str(parent_state_path)
            or tuple(previous.get("sampling_coordinates_11d", ())) != tuple(coordinates)
            or tuple(previous.get("seven_d_log10", ())) != tuple(seven_d)
            or previous.get("thermal_config") != thermal_config
        ):
            raise ValueError("Wave 1B progress manifest differs from the requested arm context")
        raw = previous
        if resume:
            prior_failure_rows = list(raw.get("failures", []))
            if prior_failure_rows:
                raw.setdefault("prior_failed_attempt_failures", []).extend(prior_failure_rows)
            raw["failures"] = []
    elif any(checkpoint_dir.glob("*.json")):
        raise ValueError("Wave 1B checkpoints exist without their progress manifest; refusing an incomplete resume")
    if previous_attempt is not None:
        history = list(raw.get("prior_failed_attempts", []))
        history.append(previous_attempt)
        raw["prior_failed_attempts"] = history
    if not raw.get("observed_rpt_capacity_rows"):
        for cycle, record in observations["rpt_qv"].items():
            raw.setdefault("observed_rpt_capacity_rows", []).append({
                "rpt_cycle": int(cycle),
                "capacity_0p1c_ah": float(record["capacity_ah"]),
                "source": record["source_path"],
                "cell_id": CELL_ID,
            })
    if not raw.get("observed_rpt_qv_rows"):
        for cycle, record in observations["rpt_qv"].items():
            qv = np.asarray(record["q_v"], dtype=np.float64)
            raw["observed_rpt_qv_rows"].extend({
                "rpt_cycle": int(cycle),
                "point_index": index,
                "q_ah": float(row[0]) * 3.5,
                "voltage_v": float(row[1]) * 1.7 + 2.5,
                "cell_id": CELL_ID,
                "source": record["source_path"],
                "data_role": "measured_cell8_RPT_QV",
            } for index, row in enumerate(qv))

    branch_metrics: dict[str, dict[str, Any]] = dict(raw.get("branch_metrics", {}))

    def checkpoint(node: str, current_engine) -> None:
        metadata_path = checkpoint_dir / f"{node}.json"
        state_path = checkpoint_dir / f"{node}.pkl"
        if metadata_path.is_file() and state_path.is_file():
            paths = {"metadata": str(metadata_path), "state": str(state_path)}
        else:
            paths = _wave1b_save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                node=node,
                arm=arm,
                engine=current_engine,
                sampling_coordinates_11d=coordinates,
                thermal_config=thermal_config,
                source_checkpoint=parent_state_path,
            )
        if not any(row.get("node") == node for row in raw.get("checkpoint_nodes", [])):
            raw.setdefault("checkpoint_nodes", []).append({"node": node, **paths})
        raw["branch_metrics"] = branch_metrics
        _wave1b_atomic_progress(progress_path, raw)
    resume_node = None
    if resume:
        for node in ("h380", "rpt300", "rpt200"):
            if (checkpoint_dir / f"{node}.json").is_file():
                resume_node = node
                engine, _resume_metadata = _wave1b_restore_checkpoint(
                    metadata_path=checkpoint_dir / f"{node}.json",
                    arm=arm,
                    seed_engine=engine,
                    expected_sampling_coordinates_11d=coordinates,
                    expected_thermal_config=thermal_config,
                )
                break
    success = True
    if resume_node is None:
        success, _ = _wave1b_run_cycles(
            engine=engine,
            cycles=range(101, 201),
            forced_code=None,
            branch="nominal_DMMHD",
            thermal_config=thermal_config,
            raw=raw,
            primary=True,
            trace_cycles=set(),
        )
        if success:
            rpt200 = _wave1b_run_rpt(
                engine=engine,
                rpt_cycle=200,
                reference=reference,
                observed_qv=observations["rpt_qv"][200]["q_v"],
                thermal_config=thermal_config,
                raw=raw,
                branch="nominal_M_to_M",
            )
            success = rpt200.get("status") == "completed"
            if success:
                checkpoint("rpt200", engine)
    if success and resume_node != "h380":
        if resume_node != "rpt300":
            success, _ = _wave1b_run_cycles(
                engine=engine,
                cycles=range(201, 301),
                forced_code=None,
                branch="nominal_M_to_M",
                thermal_config=thermal_config,
                raw=raw,
                primary=True,
                trace_cycles=set(),
            )
            if success:
                rpt300 = _wave1b_run_rpt(
                    engine=engine,
                    rpt_cycle=300,
                    reference=reference,
                    observed_qv=observations["rpt_qv"][300]["q_v"],
                    thermal_config=thermal_config,
                    raw=raw,
                    branch="nominal_M_to_H",
                )
                success = rpt300.get("status") == "completed"
                if success:
                    checkpoint("rpt300", engine)
        if success:
            success, _ = _wave1b_run_cycles(
                engine=engine,
                cycles=range(301, 381),
                forced_code=None,
                branch="nominal_M_to_H",
                thermal_config=thermal_config,
                raw=raw,
                primary=True,
                trace_cycles=set(),
            )
            if success:
                raw["cumulative_by_branch"]["h380_parent"] = dict(
                    raw["cumulative_by_branch"].get("nominal_primary", {})
                )
                checkpoint("h380", engine)
    if success:
        common_native_y = np.asarray(engine.state.last_state.y, dtype=np.float64).copy()
        common_boundary = _json_value(asdict(engine.boundary))
        common_handoff = _json_value(asdict(engine._pending_handoff))
        for code in ("H", "D"):
            branch_name = f"{code}_381_400"
            cycle_node = f"{code.lower()}_cycle400"
            cycle_metadata = checkpoint_dir / f"{cycle_node}.json"
            if cycle_metadata.is_file():
                action_engine, _ = _wave1b_restore_checkpoint(
                    metadata_path=cycle_metadata,
                    arm=arm,
                    seed_engine=engine.fork(),
                    expected_sampling_coordinates_11d=coordinates,
                    expected_thermal_config=thermal_config,
                )
            else:
                action_engine = engine.fork_counterfactual(protocol_code=code)
                raw["cumulative_by_branch"][branch_name] = dict(
                    raw["cumulative_by_branch"].get("h380_parent", {})
                )
                success, _ = _wave1b_run_cycles(
                    engine=action_engine,
                    cycles=range(381, 401),
                    forced_code=code,
                    branch=branch_name,
                    thermal_config=thermal_config,
                    raw=raw,
                    primary=(code == "H"),
                    trace_cycles=set(range(381, 401)),
                )
                if not success:
                    break
                cycle400_rows = [
                    row for row in raw["branch_cycle_capacity_rows"]
                    if row["cycle"] == 400 and row["branch"] == branch_name
                ]
                branch_metrics[f"{code}_cycle400"] = cycle400_rows[-1] if cycle400_rows else {}
                checkpoint(cycle_node, action_engine)
            if f"{code}_cycle400" not in branch_metrics:
                cycle400_rows = [
                    row for row in raw["branch_cycle_capacity_rows"]
                    if row["cycle"] == 400 and row["branch"] == branch_name
                ]
                branch_metrics[f"{code}_cycle400"] = cycle400_rows[-1] if cycle400_rows else {}

            pre_rpt_engine = action_engine.fork()
            rpt_node = f"{code.lower()}_rpt400"
            rpt_metadata_path = checkpoint_dir / f"{rpt_node}.json"
            if rpt_metadata_path.is_file():
                rpt_engine, _ = _wave1b_restore_checkpoint(
                    metadata_path=rpt_metadata_path,
                    arm=arm,
                    seed_engine=action_engine.fork(),
                    expected_sampling_coordinates_11d=coordinates,
                    expected_thermal_config=thermal_config,
                )
                rpt_row = next((
                    row for row in reversed(raw["rpt_recovery_rows"])
                    if row.get("rpt_cycle") == 400 and row.get("branch") == f"{code}_rpt"
                ), {})
                rpt_result = {
                    "status": "completed",
                    "model_time_s": rpt_row.get("duration_s"),
                }
                q01_rpt = rpt_row.get("q_0p1c_ah")
            else:
                rpt_engine = action_engine.fork()
                rpt_result = _wave1b_run_rpt(
                    engine=rpt_engine,
                    rpt_cycle=400,
                    reference=reference,
                    observed_qv=observations["rpt_qv"][400]["q_v"],
                    thermal_config=thermal_config,
                    raw=raw,
                    branch=f"{code}_rpt",
                )
                if rpt_result.get("status") != "completed":
                    success = False
                    break
                q01_rpt = next(
                    (row.get("q_0p1c_ah") for row in reversed(raw["rpt_recovery_rows"])
                     if row.get("rpt_cycle") == 400 and row.get("branch") == f"{code}_rpt"),
                    None,
                )
                branch_metrics[f"{code}_rpt"] = {
                    "q_0p1c_ah": q01_rpt,
                    "rpt_duration_s": float(rpt_result["model_time_s"]),
                    "rpt_summary": {
                        "completed_step_count": rpt_result["rpt"].get("completed_step_count"),
                        "accepted_batch_count": rpt_result["rpt"].get("accepted_batch_count"),
                    },
                }
                checkpoint(rpt_node, rpt_engine)
            rpt_engine.counterfactual_protocol_code = None
            branch_metrics.setdefault(f"{code}_rpt", {
                "q_0p1c_ah": q01_rpt,
                "rpt_duration_s": rpt_result.get("model_time_s"),
            })

            d410_node = f"{code.lower()}_rpt_d410"
            d410_metadata_path = checkpoint_dir / f"{d410_node}.json"
            if d410_metadata_path.is_file():
                rpt_engine, _ = _wave1b_restore_checkpoint(
                    metadata_path=d410_metadata_path,
                    arm=arm,
                    seed_engine=rpt_engine.fork(),
                    expected_sampling_coordinates_11d=coordinates,
                    expected_thermal_config=thermal_config,
                )
            else:
                diagnostics_done = f"{code}_rpt400_diagnostics" in raw.get("completed_stages", [])
                if not diagnostics_done:
                    rpt_probe = _wave1b_run_isolated_probe(
                        engine=rpt_engine,
                        cycle_number=400,
                        branch=f"{code}_rpt",
                        probe_label=f"{code.lower()}_rpt400_probe",
                        thermal_config=thermal_config,
                    )
                    raw["probe_rows"].append({
                        **rpt_probe,
                        "rpt_or_sham": "RPT",
                        "rpt_0p1c_capacity_ah": q01_rpt,
                        "G_rpt_probe_minus_rpt_capacity_mAh": (
                            None if q01_rpt is None
                            else (float(rpt_probe["q_1c_ah"]) - float(q01_rpt)) * 1000.0
                        ),
                    })
                    branch_metrics[f"{code}_rpt"]["q_0p1c_probe_ah"] = float(rpt_probe["q_1c_ah"])
                    rpt_sham = _wave1b_calibrate_sham(
                        base_engine=pre_rpt_engine,
                        rpt_engine=rpt_engine,
                        branch=code,
                        rpt_duration_s=float(rpt_result["model_time_s"]),
                    )
                    sham_record = {key: value for key, value in rpt_sham.items() if key != "engine"}
                    sham_record.update(arm=arm, branch=code, rpt_cycle=400)
                    raw["sham_rows"].append(sham_record)
                    sham_engine = rpt_sham.get("engine")
                    if sham_engine is not None:
                        sham_probe = _wave1b_sham_capacity_probe(
                            sham_engine,
                            cycle_number=400,
                            branch=code,
                            thermal_config=thermal_config,
                        )
                        raw["probe_rows"].append({
                            **sham_probe,
                            "rpt_or_sham": "Sham",
                            "rpt_0p1c_capacity_ah": q01_rpt,
                            "G_rpt_probe_minus_rpt_capacity_mAh": (
                                None if q01_rpt is None
                                else (float(sham_probe["q_1c_ah"]) - float(q01_rpt)) * 1000.0
                            ),
                        })
                        branch_metrics[f"{code}_sham"] = {
                            "q_0p1c_probe_ah": float(sham_probe["q_1c_ah"]),
                            "match_gate": rpt_sham.get("match_gate"),
                            "sham": sham_record,
                        }
                    else:
                        branch_metrics[f"{code}_sham"] = {
                            "q_0p1c_probe_ah": None,
                            "match_gate": None,
                            "sham": sham_record,
                        }
                    direct400 = _wave1b_probe_pair(
                        engine=pre_rpt_engine,
                        cycle_number=400,
                        branch=f"{code}_H400",
                        thermal_config=thermal_config,
                    )
                    raw["probe_rows"].append(direct400)
                    raw.setdefault("completed_stages", []).append(f"{code}_rpt400_diagnostics")
                    raw["branch_metrics"] = branch_metrics
                    _wave1b_atomic_progress(progress_path, raw)

                success, _ = _wave1b_run_cycles(
                    engine=rpt_engine,
                    cycles=range(401, 411),
                    forced_code="D",
                    branch=f"{code}_rpt",
                    thermal_config=thermal_config,
                    raw=raw,
                    primary=(code == "H"),
                    trace_cycles=set(range(401, 411)),
                )
                if not success:
                    break
                d401_row = next(
                    row for row in reversed(raw["branch_cycle_capacity_rows"])
                    if int(row["cycle"]) == 401 and row["branch"] == f"{code}_rpt"
                )
                branch_metrics[f"{code}_rpt"]["q_1c_ah"] = d401_row["q_1c_ah"]
                branch_metrics[f"{code}_cycle401"] = d401_row
                direct401 = _wave1b_probe_pair(
                    engine=rpt_engine,
                    cycle_number=401,
                    branch=f"{code}_D401",
                    thermal_config=thermal_config,
                )
                raw["probe_rows"].append(direct401)
                checkpoint(d410_node, rpt_engine)

            rpt500_node = f"{code.lower()}_rpt500"
            rpt500_metadata_path = checkpoint_dir / f"{rpt500_node}.json"
            if rpt500_metadata_path.is_file():
                rpt_engine, _ = _wave1b_restore_checkpoint(
                    metadata_path=rpt500_metadata_path,
                    arm=arm,
                    seed_engine=rpt_engine.fork(),
                    expected_sampling_coordinates_11d=coordinates,
                    expected_thermal_config=thermal_config,
                )
            else:
                success, _ = _wave1b_run_cycles(
                    engine=rpt_engine,
                    cycles=range(411, 501),
                    forced_code="D",
                    branch=f"{code}_rpt",
                    thermal_config=thermal_config,
                    raw=raw,
                    primary=(code == "H"),
                    trace_cycles=set(),
                )
                if not success:
                    break
                rpt500 = _wave1b_run_rpt(
                    engine=rpt_engine,
                    rpt_cycle=500,
                    reference=reference,
                    observed_qv=observations["rpt_qv"][500]["q_v"],
                    thermal_config=thermal_config,
                    raw=raw,
                    branch=f"{code}_rpt_H_to_D",
                )
                if rpt500.get("status") != "completed":
                    success = False
                    break
                checkpoint(rpt500_node, rpt_engine)

        if success:
            if not np.array_equal(common_native_y, np.asarray(engine.state.last_state.y, dtype=np.float64)):
                raise RuntimeError("Wave 1B branch execution mutated the H380 common parent")
            if common_boundary != _json_value(asdict(engine.boundary)) or common_handoff != _json_value(asdict(engine._pending_handoff)):
                raise RuntimeError("Wave 1B branch execution mutated the H380 common parent inventories")

    for code in ("H", "D"):
        branch = f"{code}_rpt"
        if any(row.get("branch") == branch for row in raw["q1_q10_rows"]):
            continue
        values = [
            float(row["q_1c_ah"])
            for row in raw["branch_cycle_capacity_rows"]
            if row.get("branch") == branch and 401 <= int(row["cycle"]) <= 500
        ]
        raw["q1_q10_rows"].append({
            "branch": branch,
            "q1_to_q10_ah": values[:10],
            "raw_q1_minus_q10_mAh": (
                float((values[0] - values[9]) * 1000.0) if len(values) >= 10 else None
            ),
            "fixed_denominator": 10,
            "valid_count": min(10, len(values)),
        })

    _wave1b_build_analysis(
        arm=arm,
        raw=raw,
        observations=observations,
        metrics_by_branch=branch_metrics,
        thermal_config=thermal_config,
    )
    completed_rpt_nodes = {
        int(row["rpt_cycle"])
        for row in raw["rpt_recovery_rows"]
        if row.get("full_rpt_protocol_complete") is True
    }
    completed_rpt_branches = {
        (int(row["rpt_cycle"]), str(row["branch"]))
        for row in raw["rpt_recovery_rows"]
        if row.get("full_rpt_protocol_complete") is True
    }
    actual_capacity_rows = [
        row for row in raw["cycle_capacity_rows"]
        if row.get("branch") in {"nominal_DMMHD", "nominal_M_to_M", "nominal_M_to_H", "H_381_400", "H_rpt"}
    ]
    success = bool(
        success
        and {200, 300, 400, 500}.issubset(completed_rpt_nodes)
        and {
            (400, "H_rpt"),
            (400, "D_rpt"),
            (500, "H_rpt_H_to_D"),
            (500, "D_rpt_H_to_D"),
        }.issubset(completed_rpt_branches)
        and not raw["failures"]
        and len(actual_capacity_rows) == 400
        and raw.get("trajectory_shape_comparison", {}).get("status") == "completed"
        and bool(raw.get("conservation_rows"))
        and all(row.get("passed") is True for row in raw["conservation_rows"])
        and len(raw["sham_rows"]) == 2
        and all(
            isinstance(row.get("match_gate"), Mapping)
            and row["match_gate"].get("passed") is True
            and row.get("conservation_passed") is True
            for row in raw["sham_rows"]
        )
    )
    raw.update({
        "status": "completed" if success else "incomplete_or_failed",
        "fixed_rpt_denominator": [200, 300, 400, 500],
        "completed_rpt_cycles": sorted(completed_rpt_nodes),
        "primary_trajectory_cycle_count": len(actual_capacity_rows),
        "expected_primary_trajectory_cycle_count": 400,
        "rpt_trajectory_windows": {
            "RPT200_to_RPT300": "M to M",
            "RPT300_to_RPT400": "M to H",
            "RPT400_to_RPT500": "H to D",
        },
        "branch_contract": {
            "common_parent_checkpoint": "clean_native_RPT100_tail",
            "H380_shared_parent": True,
            "H_and_D_381_to_400_are_counterfactual_forks": True,
            "each_action_fork_has_full_RPT400_and_equal_time_equal_negative_sto_sham": True,
            "sham_continuation_eligibility": False,
            "D401_to_D410_continues_full_RPT400_branches_only": True,
            "no_extra_12_or_24_hour_rest": True,
        },
        "mechanism_benchmarks": raw["mechanism_analysis"][
            "reversible_plated_lithium_benchmarks"
        ],
        "provenance": dict(raw["provenance"]),
        "quality_flags": dict(QUALITY_FLAGS),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "release_ready": False,
        "exact_waveform_match": False,
    })
    if target_path.exists():
        _wave1b_atomic_progress(target_path, raw)
    else:
        atomic_json(target_path, raw)
    return raw
