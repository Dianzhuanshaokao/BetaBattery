"""Issue #39 independent research tools for heterogeneous twin-branch pairing.

This module intentionally does not modify the formal MJ1 model/engine defaults.
It builds reproducible U0/T1/T2/T3/U3 pairing configurations compatible with
the Issue #37 official-boundary twin runner, summarizes spatial vs mean-coefficient
capacity effects, extracts diagnostic time series, and provides small pure
consistency/conservation helpers for unit tests and future approved runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class PairingConfigurationError(ValueError):
    """Raised when a heterogeneous pairing configuration is invalid."""


@dataclass(frozen=True)
class PairingArm:
    label: str
    role: str
    weights: tuple[float, ...]
    lam_values: tuple[float, ...]
    lam_ratios: tuple[float, ...]
    f: float | None
    lambda_value: float | None
    ratio_r: float | None
    paired_group: str | None

    def __post_init__(self) -> None:
        if not self.weights or any((not math.isfinite(w) or w <= 0.0) for w in self.weights):
            raise PairingConfigurationError("weights must be positive finite values")
        if abs(sum(self.weights) - 1.0) > 1e-12:
            raise PairingConfigurationError("weights must sum to 1")
        if len(self.weights) != len(self.lam_values) or len(self.weights) != len(self.lam_ratios):
            raise PairingConfigurationError("weights, lam_values and lam_ratios must have equal length")
        if any((not math.isfinite(v) or v <= 0.0) for v in self.lam_values + self.lam_ratios):
            raise PairingConfigurationError("LAM values and ratios must be positive finite")

    @property
    def area_weighted_mean_lam(self) -> float:
        return float(sum(w * k for w, k in zip(self.weights, self.lam_values)))

    @property
    def area_weighted_mean_ratio(self) -> float:
        return float(sum(w * k for w, k in zip(self.weights, self.lam_ratios)))

    def record(self, base_lam: float) -> dict[str, Any]:
        return {
            "label": self.label,
            "role": self.role,
            "weights": list(self.weights),
            "lam_values": list(self.lam_values),
            "lam_ratios_to_base": [float(k / base_lam) for k in self.lam_values],
            "configured_ratios": list(self.lam_ratios),
            "area_weighted_mean_lam": self.area_weighted_mean_lam,
            "area_weighted_mean_ratio": self.area_weighted_mean_ratio,
            "f": self.f,
            "lambda_value": self.lambda_value,
            "ratio_r": self.ratio_r,
            "paired_group": self.paired_group,
        }

    def to_arm_spec(self, base_lam: float) -> Any:
        """Convert lazily to Issue #37 ArmSpec without importing it at module import time."""
        from cccv_simulation.issue37_experiments import ArmSpec

        return ArmSpec(self.label, list(self.weights), list(self.lam_values))


def build_pairing_config(
    base_lam: float,
    *,
    f: float = 0.2,
    lambdas: Sequence[float] = (1.0, 3.0),
    t2_ratio: float = 4.0,
    u3_recal_lam_ratio: float | None = None,
) -> dict[str, Any]:
    """Build the approved-first-round U0/T1/T2/T3/U3 (and optional U3_recal) plan.

    Definitions follow Issue #39:
      T2: k_A = k0/(1-f+f*r), k_B = r*k_A (area-weighted mean = k0)
      T3: k_A = k0, k_B = lambda*k0
      U3: uniform k = (1-f)*k_A + f*k_B = k0*(1-f+f*lambda)
    lambda=1 is an alias of T1 (and U3 is an alias of U0), so no duplicate arm is
    emitted; the alias relation is recorded explicitly.
    """

    base_lam = float(base_lam)
    f = float(f)
    if not math.isfinite(base_lam) or base_lam <= 0.0:
        raise PairingConfigurationError("base_lam must be positive finite")
    if not math.isfinite(f) or not 0.0 < f < 1.0:
        raise PairingConfigurationError("f must lie strictly between 0 and 1")
    if not math.isfinite(t2_ratio) or t2_ratio <= 0.0:
        raise PairingConfigurationError("t2_ratio must be positive finite")
    lam_values = [float(value) for value in lambdas]
    if not lam_values or any((not math.isfinite(v) or v <= 0.0) for v in lam_values):
        raise PairingConfigurationError("lambdas must be a non-empty positive finite sequence")

    weights = (float(1.0 - f), float(f))
    arms: list[PairingArm] = [
        PairingArm(
            label="u0_uniform_k0",
            role="uniform_baseline",
            weights=(1.0,),
            lam_values=(base_lam,),
            lam_ratios=(1.0,),
            f=None,
            lambda_value=None,
            ratio_r=None,
            paired_group=None,
        ),
        PairingArm(
            label="t1_twin_r1",
            role="twin_same_param",
            weights=weights,
            lam_values=(base_lam, base_lam),
            lam_ratios=(1.0, 1.0),
            f=f,
            lambda_value=None,
            ratio_r=1.0,
            paired_group="same_param",
        ),
    ]
    t2_mean_ratio = 1.0 / (1.0 - f + f * t2_ratio)
    t2_ratios = (t2_mean_ratio, t2_ratio * t2_mean_ratio)
    arms.append(
        PairingArm(
            label=f"t2_twin_r{t2_ratio:g}",
            role="fixed_mean",
            weights=weights,
            lam_values=tuple(base_lam * value for value in t2_ratios),
            lam_ratios=t2_ratios,
            f=f,
            lambda_value=None,
            ratio_r=t2_ratio,
            paired_group="t2_fixed_mean",
        )
    )
    skipped_aliases: list[dict[str, Any]] = []
    for lam in lam_values:
        if abs(lam - 1.0) <= 1e-12:
            skipped_aliases.append(
                {
                    "lambda": lam,
                    "t3_equivalent_to": "t1_twin_r1",
                    "u3_equivalent_to": "u0_uniform_k0",
                    "reason": "lambda=1 has identical branch coefficients to T1/U0",
                }
            )
            continue
        t3_label = f"t3_twin_lambda{lam:g}"
        u3_mean_ratio = (1.0 - f) + f * lam
        arms.append(
            PairingArm(
                label=t3_label,
                role="t3_fixed_normal_region",
                weights=weights,
                lam_values=(base_lam, base_lam * lam),
                lam_ratios=(1.0, lam),
                f=f,
                lambda_value=lam,
                ratio_r=None,
                paired_group=f"lambda_{lam:g}",
            )
        )
        arms.append(
            PairingArm(
                label=f"u3_uniform_lambda{lam:g}",
                role="u3_matched_mean",
                weights=(1.0,),
                lam_values=(base_lam * u3_mean_ratio,),
                lam_ratios=(u3_mean_ratio,),
                f=None,
                lambda_value=lam,
                ratio_r=None,
                paired_group=f"lambda_{lam:g}",
            )
        )
    if u3_recal_lam_ratio is not None:
        ratio = float(u3_recal_lam_ratio)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise PairingConfigurationError("u3_recal_lam_ratio must be positive finite")
        arms.append(
            PairingArm(
                label="u3_recal_uniform",
                role="recalibrated_uniform",
                weights=(1.0,),
                lam_values=(base_lam * ratio,),
                lam_ratios=(ratio,),
                f=None,
                lambda_value=None,
                ratio_r=None,
                paired_group="recalibrated_uniform",
            )
        )
    return {
        "schema_version": 1,
        "base_lam": base_lam,
        "f": f,
        "weights": list(weights),
        "t2_ratio": t2_ratio,
        "lambdas_requested": lam_values,
        "arms": [arm.record(base_lam) for arm in arms],
        "skipped_aliases": skipped_aliases,
        "u3_recal": {
            "required_for_minimal_scan": True,
            "lam_ratio": None if u3_recal_lam_ratio is None else float(u3_recal_lam_ratio),
            "note": "must be calibrated on the same early observation budget without future endpoints",
        },
        "effect_definitions": {
            "capacity_loss": "L_arm = Q_start - Q_end",
            "mean_coefficient_effect": "L(U3_lambda) - L(U0)",
            "spatial_increment": "L(T3_lambda) - L(U3_lambda)",
            "t2_fixed_mean_increment": "L(T2_r) - L(U0)",
            "recalibrated_uniform_effect": "L(U3_recal) - L(U0)",
        },
    }


def _capacity_fit(caps: np.ndarray) -> dict[str, Any]:
    n = caps.size
    result = {
        "first": float(caps[0]) if n else None,
        "last": float(caps[-1]) if n else None,
        "capacity_loss_mah": float(caps[0] - caps[-1]) if n else None,
    }
    if n >= 2:
        x = np.arange(n, dtype=float)
        result["linear_slope_mah_per_cycle"] = float(np.polyfit(x, caps, 1)[0])
    if n >= 3:
        result["quadratic_coefficient_mah_per_cycle2"] = float(
            np.polyfit(np.arange(n, dtype=float), caps, 2)[0]
        )
    return result




def pairing_arm_specs(config: Mapping[str, Any]) -> list[Any]:
    """Reconstruct Issue #37 ArmSpec objects from a saved pairing config."""

    from cccv_simulation.issue37_experiments import ArmSpec

    return [
        ArmSpec(item["label"], list(item["weights"]), list(item["lam_values"]))
        for item in config.get("arms", [])
    ]


def calculate_pairing_effects(
    capacity_by_arm: Mapping[str, Sequence[float]],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute L(T3)-L(U3), L(U3)-L(U0) and related capacity differences."""

    arms = {item["label"]: item for item in config.get("arms", [])}
    capacities = {
        label: np.asarray(values, dtype=float).reshape(-1)
        for label, values in capacity_by_arm.items()
        if label in arms and len(values) > 0
    }
    if "u0_uniform_k0" not in capacities:
        raise PairingConfigurationError("u0_uniform_k0 capacity trajectory is required")
    u0 = capacities["u0_uniform_k0"]
    per_arm: dict[str, Any] = {}
    for label, caps in capacities.items():
        entry = _capacity_fit(caps)
        length = min(caps.size, u0.size)
        if label != "u0_uniform_k0" and length > 0:
            diff = caps[:length] - u0[:length]
            entry["difference_vs_u0"] = {
                "first_mah": float(diff[0]),
                "final_mah": float(diff[-1]),
                "max_abs_mah": float(np.max(np.abs(diff))),
            }
        per_arm[label] = entry
    effects: dict[str, Any] = {}
    for arm in config.get("arms", []):
        if arm.get("role") != "t3_fixed_normal_region":
            continue
        lam = arm.get("lambda_value")
        group = arm.get("paired_group")
        u3_label = next(
            (
                item["label"]
                for item in config["arms"]
                if item.get("paired_group") == group and item.get("role") == "u3_matched_mean"
            ),
            None,
        )
        if arm["label"] not in capacities or u3_label not in capacities:
            continue
        t3_loss = per_arm[arm["label"]]["capacity_loss_mah"]
        u3_loss = per_arm[u3_label]["capacity_loss_mah"]
        u0_loss = per_arm["u0_uniform_k0"]["capacity_loss_mah"]
        diff = capacities[arm["label"]] - capacities[u3_label]
        entry = {
            "lambda": lam,
            "t3_arm": arm["label"],
            "u3_arm": u3_label,
            "mean_coefficient_effect_mah": float(u3_loss - u0_loss),
            "spatial_increment_mah": float(t3_loss - u3_loss),
            "first_capacity_difference_mah": float(diff[0]),
            "final_capacity_difference_mah": float(diff[-1]),
            "relative_to_first_final_mah": float((diff[-1] - diff[0])),
            "difference_max_abs_mah": float(np.max(np.abs(diff))),
        }
        if diff.size >= 2:
            entry["difference_linear_slope_mah_per_cycle"] = float(
                np.polyfit(np.arange(diff.size, dtype=float), diff, 1)[0]
            )
        if diff.size >= 3:
            entry["difference_quadratic_coefficient_mah_per_cycle2"] = float(
                np.polyfit(np.arange(diff.size, dtype=float), diff, 2)[0]
            )
        effects[f"lambda_{lam:g}"] = entry
    t2 = next((item for item in config["arms"] if item.get("role") == "fixed_mean"), None)
    if t2 is not None and t2["label"] in capacities:
        effects["t2_fixed_mean"] = {
            "t2_arm": t2["label"],
            "spatial_increment_vs_u0_mah": float(
                per_arm[t2["label"]]["capacity_loss_mah"]
                - per_arm["u0_uniform_k0"]["capacity_loss_mah"]
            ),
        }
    recal = next((item for item in config["arms"] if item.get("role") == "recalibrated_uniform"), None)
    if recal is not None and recal["label"] in capacities:
        effects["recalibrated_uniform"] = {
            "arm": recal["label"],
            "effect_vs_u0_mah": float(
                per_arm[recal["label"]]["capacity_loss_mah"]
                - per_arm["u0_uniform_k0"]["capacity_loss_mah"]
            ),
        }
    return {"per_arm": per_arm, "effects": effects}


def extract_diagnostic_rows(report_payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract per-cycle capacities, differences, LAM/share/wetting/plating diagnostics."""

    arms = list(report_payload.get("arms", []))
    capacity_arrays = {
        arm["name"]: np.asarray([float(c["discharge_capacity_mah"]) for c in arm.get("cycles", [])], dtype=float)
        for arm in arms
    }
    u0_name = next((name for name in capacity_arrays if name.startswith("u0_")), None)
    u0_caps = capacity_arrays.get(u0_name) if u0_name else None
    rows: list[dict[str, Any]] = []
    for arm in arms:
        name = arm["name"]
        weights = [float(w) for w in arm.get("weights", [1.0])]
        cycles = arm.get("cycles", [])
        caps = capacity_arrays[name]
        initial_branches = (arm.get("initial_diagnostics") or {}).get("branches", [])
        lam_init = []
        active_init = []
        for index in range(len(weights)):
            variables = initial_branches[index].get("variables", {}) if index < len(initial_branches) else {}
            lam_entry = variables.get("Loss of lithium due to loss of active material in negative electrode [mol]")
            active_entry = variables.get("Negative electrode active material volume fraction")
            lam_init.append(None if lam_entry is None else float(lam_entry.get("mean")))
            active_init.append(None if active_entry is None else float(active_entry.get("mean")))
        for i, cycle_record in enumerate(cycles):
            cycle = int(cycle_record["cycle_number"])
            cap = float(caps[i]) if i < caps.size else float("nan")
            row: dict[str, Any] = {
                "arm": name,
                "cycle": cycle,
                "capacity_mah": cap,
                "cumulative_fade_mah": float(caps[0] - cap) if caps.size else None,
                "capacity_loss_this_cycle_mah": (
                    float(caps[i - 1] - cap) if i > 0 else None
                ),
            }
            if u0_caps is not None and u0_caps.size > i:
                row["capacity_diff_vs_u0_mah"] = float(cap - u0_caps[i])
                row["capacity_diff_vs_u0_relative_cycle_start_mah"] = float(
                    (cap - u0_caps[i]) - (caps[0] - u0_caps[0])
                )
            if i >= 1:
                window = min(5, i + 1)
                row["local_fade_slope_5cyc_mah_per_cycle"] = float(
                    -np.polyfit(np.arange(window, dtype=float), caps[i - window + 1 : i + 1], 1)[0]
                )
            if i >= 2:
                window = min(11, i + 1)
                row["local_capacity_curvature_11cyc_mah_per_cycle2"] = float(
                    np.polyfit(np.arange(window, dtype=float), caps[i - window + 1 : i + 1], 2)[0]
                )
            end_branches = (cycle_record.get("end_diagnostics") or {}).get("branches", [])
            update = cycle_record.get("boundary_update") or {}
            update_branches = update.get("branches") or []
            share_devs = []
            for b_index, branch in enumerate(end_branches):
                variables = branch.get("variables", {})
                def mean(key: str) -> float | None:
                    entry = variables.get(key)
                    return None if entry is None else entry.get("mean")
                def minimum(key: str) -> float | None:
                    entry = variables.get(key)
                    return None if entry is None else entry.get("min")
                weight = weights[b_index] if b_index < len(weights) else 1.0
                share = branch.get("current_share")
                if share is not None:
                    share_devs.append(abs(float(share) - weight))
                lam = mean("Loss of lithium due to loss of active material in negative electrode [mol]")
                active = mean("Negative electrode active material volume fraction")
                row[f"b{b_index}_fraction"] = branch.get("fraction")
                row[f"b{b_index}_current_share"] = share
                row[f"b{b_index}_share_minus_weight"] = (
                    None if share is None else float(share) - weight
                )
                row[f"b{b_index}_lam_loss_mol"] = lam
                row[f"b{b_index}_lam_areal_increment_mol_per_weight"] = (
                    None
                    if lam is None or b_index >= len(lam_init) or lam_init[b_index] is None
                    else float((lam - lam_init[b_index]) / weight)
                )
                row[f"b{b_index}_active_material_mean"] = active
                row[f"b{b_index}_active_material_change"] = (
                    None
                    if active is None or b_index >= len(active_init) or active_init[b_index] is None
                    else float(active - active_init[b_index])
                )
                row[f"b{b_index}_plating_overpotential_min_v"] = minimum(
                    "X-averaged negative electrode lithium plating reaction overpotential [V]"
                )
                row[f"b{b_index}_plating_inventory_mol"] = mean(
                    "Loss of lithium to negative lithium plating [mol]"
                )
                row[f"b{b_index}_dead_li_concentration_mean_mol_m3"] = mean(
                    "Negative dead lithium concentration [mol.m-3]"
                )
                if b_index < len(update_branches):
                    ub = update_branches[b_index]
                    total_fraction = sum(float(x["new_fraction"]) for x in update_branches)
                    fraction = float(ub["new_fraction"])
                    row[f"b{b_index}_new_fraction"] = fraction
                    row[f"b{b_index}_wetting_fraction_share"] = (
                        fraction / total_fraction if total_fraction else None
                    )
                    row[f"b{b_index}_wetting_fraction_share_minus_weight"] = (
                        fraction / total_fraction - weight if total_fraction else None
                    )
                    row[f"b{b_index}_beta"] = ub.get("beta")
                    row[f"b{b_index}_dry_pore_after_m3"] = ub.get("dry_pore_after_m3")
                    row[f"b{b_index}_accessible_pore_volume_m3"] = (
                        (ub.get("next_local") or {}).get("pore_volume_m3")
                    )
            row["max_abs_share_minus_weight"] = max(share_devs) if share_devs else None
            rows.append(row)
    return rows


def summarize_conservation(report_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize branch-boundary Li/EC/pore residuals and audit status per arm."""

    out: dict[str, Any] = {}
    for arm in report_payload.get("arms", []):
        residual_li = []
        residual_ec = []
        residual_pore = []
        audit_ok = True
        fraction_sums = []
        for cycle in arm.get("cycles", []):
            update = cycle.get("boundary_update")
            if not isinstance(update, Mapping):
                continue
            branches = update.get("branches") or []
            if not branches:
                continue
            fraction_sums.append(float(sum(float(b["new_fraction"]) for b in branches)))
            for branch in branches:
                diagnostics = branch.get("external_diagnostics") or {}
                residual_ec.append(abs(float(diagnostics.get("reaction_ec_balance_residual_mol", 0.0))))
                residual_pore.append(
                    abs(float(diagnostics.get("physical_pore_volume_conservation_residual_m3", 0.0)))
                )
                if not bool((branch.get("audit") or {}).get("passed", False)):
                    audit_ok = False
            if "whole_cell_lithium_residual_sum_mol" in update:
                residual_li.append(abs(float(update["whole_cell_lithium_residual_sum_mol"])))
        if not residual_li and not fraction_sums:
            continue
        out[arm["name"]] = {
            "max_whole_cell_lithium_residual_mol": max(residual_li) if residual_li else None,
            "max_reaction_ec_balance_residual_mol": max(residual_ec) if residual_ec else None,
            "max_physical_pore_conservation_residual_m3": max(residual_pore) if residual_pore else None,
            "fraction_sum_first_last": (
                [fraction_sums[0], fraction_sums[-1]] if fraction_sums else None
            ),
            "all_branch_audits_passed": audit_ok,
        }
    return out


DEFAULT_CONSISTENCY_THRESHOLDS = {
    "capacity_abs_diff_mah": 1e-3,
    "phase_duration_abs_diff_s": 0.05,
    "phase_dq_abs_diff_mah": 1e-3,
    "voltage_abs_diff_v": 1e-4,
    "fraction_sum_abs_diff": 1e-8,
    "dry_pore_sum_abs_diff_m3": 1e-14,
    "lam_sum_abs_diff_mol": 1e-10,
    "whole_cell_lithium_residual_mol": 2e-9,
    "conserved_ec_diff_mol": 1e-8,
}


def compare_same_param_consistency(
    reference_metrics: Mapping[str, float],
    twin_metrics: Mapping[str, float],
    *,
    thresholds: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compare P0/uniform-like and same-parameter twin metrics against thresholds."""

    limits = dict(DEFAULT_CONSISTENCY_THRESHOLDS)
    if thresholds:
        limits.update({key: float(value) for key, value in thresholds.items()})
    required = list(limits)
    diffs: dict[str, float] = {}
    gates: dict[str, bool] = {}
    for key, limit in limits.items():
        if key not in reference_metrics or key not in twin_metrics:
            diffs[key] = float("inf")
            gates[key] = False
            continue
        diff = abs(float(reference_metrics[key]) - float(twin_metrics[key]))
        diffs[key] = diff
        gates[key] = bool(math.isfinite(diff) and diff <= limit)
    return {
        "passed": bool(all(gates.values())),
        "differences": diffs,
        "gates": gates,
        "thresholds": limits,
        "missing_metrics": [key for key in required if key not in reference_metrics or key not in twin_metrics],
    }


def write_diagnostic_bundle(
    report_payload: Mapping[str, Any],
    output_dir: Path,
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write CSV/JSON diagnostics for a run without overwriting existing outputs."""

    import csv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = extract_diagnostic_rows(report_payload)
    csv_path = output_dir / "issue39_twin_diagnostics.csv"
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    effects = None
    if config is not None:
        capacities = {
            arm["name"]: [float(c["discharge_capacity_mah"]) for c in arm.get("cycles", [])]
            for arm in report_payload.get("arms", [])
        }
        effects = calculate_pairing_effects(capacities, config)
    conservation = summarize_conservation(report_payload)
    summary = {
        "schema_version": 1,
        "rows": len(rows),
        "diagnostics_csv": str(csv_path),
        "pairing_effects": effects,
        "conservation": conservation,
    }
    json_path = output_dir / "issue39_twin_diagnostics_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    return summary
