"""Low-cost (30-50 run) MSCC 7D identifiability precheck scaffold.

Implements §5 of ``joule_mj1_7d_mscc_interval_contract.md``:
1. Balanced 30-50 sample design spanning central 7D prior perturbations,
   four MSCC charging regimes, and registered ``development`` cells only.
2. Zero-oracle external observable extraction from MSCC cycle traces and
   terminal 0.1C RPT diagnostics.
3. Empirical Jacobian, Fisher information matrix, per-dimension SNR,
   Cramer-Rao bound ratio, cross-collinearity, and completion/early-CV accounting.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from mscc_simulation.endpoint_continuation import write_json_atomic
from mscc_simulation.mscc_engine import validate_mscc_action
from identification_7d.prior import (
    DEFAULT_PRIOR_PATH,
    PARAMETER_ORDER,
    TriangularLogParameter,
    load_li2025_7d_prior,
)
from project_paths import PROJECT_ROOT, data_root, results_root


DEFAULT_SPLIT_PATH = PROJECT_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"

OBSERVABLE_NAMES: tuple[str, ...] = (
    "mean_charge_time_s",
    "mean_mscc_charge_time_s",
    "mean_return_discharge_time_s",
    "early_cv_fraction",
    "cv_time_fraction",
    "charge_time_drift_s",
    "max_terminal_voltage_v",
    "min_return_voltage_v",
    "max_temperature_k",
    "end_discharge_capacity_ah",
    "end_charge_capacity_ah",
    "capacity_fade_ah",
    "end_qv_mean_v",
    "end_qv_std_v",
)

# Resolution scales used only as dimensionless Fisher sensitivity rulers, never as
# calibrated hardware instrument noise models.
DEFAULT_OBS_NOISE_SCALES: dict[str, float] = {
    "mean_charge_time_s": 15.0,
    "mean_mscc_charge_time_s": 15.0,
    "mean_return_discharge_time_s": 10.0,
    "early_cv_fraction": 0.10,
    "cv_time_fraction": 0.02,
    "charge_time_drift_s": 5.0,
    "max_terminal_voltage_v": 0.005,
    "min_return_voltage_v": 0.010,
    "max_temperature_k": 0.5,
    "end_discharge_capacity_ah": 0.010,
    "end_charge_capacity_ah": 0.010,
    "capacity_fade_ah": 0.010,
    "end_qv_mean_v": 0.005,
    "end_qv_std_v": 0.005,
}

MSCC_ACTION_REGIMES: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("low_conservative", (0.65, 0.65, 0.55, 0.50)),
    ("nominal_balanced", (1.25, 1.15, 0.90, 0.70)),
    ("front_loaded_fast", (1.90, 1.70, 1.15, 0.75)),
    ("aggressive_upper", (1.95, 1.90, 1.45, 0.95)),
)

FORBIDDEN_ORACLE_FIELDS: frozenset[str] = frozenset(
    {
        "negative_electrode_potential_v",
        "eta_plating",
        "l_sei",
        "delta_l_sei",
        "sei_thickness_m",
        "plated_lithium_mol",
        "dead_lithium_mol",
        "dead_lithium_decay",
        "cs_surf_ne",
        "cs_surf_pe",
        "delta_phi_e",
        "delta_temp_core_surf",
        "mechanical_lam_increment_mol",
        "loss_increments_mol",
        "privileged_obs",
        "oracle",
    }
)
_FORBIDDEN_ORACLE_SUBSTRINGS: tuple[str, ...] = (
    "negative_electrode_potential",
    "eta_plating",
    "delta_l_sei",
    "l_sei",
    "sei_thickness",
    "plated_li",
    "dead_li",
    "cs_surf_",
    "delta_phi_e",
    "delta_temp_core_surf",
    "privileged_obs",
)

_RAW_ENGINE_INTERNAL_STRIP_KEYS: frozenset[str] = frozenset(
    {"degradation", "degradation_units", "loss_increments_mol", "mechanical_lam_increment_mol"}
)
_TRAJECTORY_STEP_LEDGER_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "handoff",
        "dryout_observables",
        "boundary_update",
        "mechanical_lam_increment_mol",
        "whole_cell_lithium_balance_residual_mol",
    }
)


def _triangular_mean_and_std(spec: TriangularLogParameter) -> tuple[float, float]:
    a, c, b = float(spec.lower), float(spec.mode), float(spec.upper)
    mean = (a + c + b) / 3.0
    var = max((a * a + b * b + c * c - a * b - a * c - b * c) / 18.0, 1e-12)
    return float(mean), float(math.sqrt(var))


def _triangular_ppf(u: np.ndarray, lower: float, mode: float, upper: float) -> np.ndarray:
    c = (mode - lower) / (upper - lower)
    out = np.empty_like(u, dtype=np.float64)
    left = u <= c
    out[left] = lower + np.sqrt(np.maximum(u[left], 0.0) * (upper - lower) * (mode - lower))
    out[~left] = upper - np.sqrt(np.maximum(1.0 - u[~left], 0.0) * (upper - lower) * (upper - mode))
    return np.clip(out, lower, upper)


def _latin_hypercube(n_rows: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    grid = np.empty((n_rows, n_dims), dtype=np.float64)
    for col in range(n_dims):
        perm = rng.permutation(n_rows)
        jitter = rng.uniform(0.0, 1.0, size=n_rows)
        grid[:, col] = (perm + jitter) / float(n_rows)
    return grid


def _load_development_cell_ids(split_path: Path) -> list[int]:
    payload = json.loads(Path(split_path).read_text(encoding="utf-8"))
    cell_ids = payload.get("cell_ids", {}).get("development")
    if not isinstance(cell_ids, list) or not cell_ids:
        raise ValueError(f"Development cell_ids missing or empty in {split_path}")
    return [int(cid) for cid in cell_ids]


def generate_mscc_7d_precheck_design(
    *,
    n_samples: int = 40,
    seed: int = 2026,
    cycles_per_run: int = 5,
    start_rpt_cycles: Sequence[int] = (200,),
    split_path: str | Path | None = None,
    prior_path: str | Path | None = None,
    candidate_cell_ids: Sequence[int] | None = None,
    fd_step_tilde: float = 0.5,
) -> dict[str, Any]:
    """Generate a balanced 30-50 sample precheck design across 7D prior and MSCC regimes."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not (30 <= n_samples <= 50):
        raise ValueError(
            f"MSCC 7D precheck budget n_samples must lie in [30, 50], got {n_samples!r}."
        )
    if isinstance(cycles_per_run, bool) or not isinstance(cycles_per_run, int) or cycles_per_run <= 0:
        raise ValueError("cycles_per_run must be a positive integer.")

    resolved_split = Path(split_path) if split_path is not None else DEFAULT_SPLIT_PATH
    resolved_prior = Path(prior_path) if prior_path is not None else DEFAULT_PRIOR_PATH
    dev_cells = _load_development_cell_ids(resolved_split)
    if candidate_cell_ids is not None:
        filtered = [int(cid) for cid in candidate_cell_ids]
        if not filtered:
            raise ValueError("candidate_cell_ids cannot be empty when supplied.")
        non_dev = sorted(set(filtered) - set(dev_cells))
        if non_dev:
            raise ValueError(
                f"candidate_cell_ids must belong strictly to development split; got non-dev={non_dev}."
            )
        dev_cells = filtered
    specs = load_li2025_7d_prior(resolved_prior)

    prior_records: list[dict[str, Any]] = []
    mode_vec = np.empty(len(specs), dtype=np.float64)
    mean_vec = np.empty(len(specs), dtype=np.float64)
    std_vec = np.empty(len(specs), dtype=np.float64)
    lower_vec = np.empty(len(specs), dtype=np.float64)
    upper_vec = np.empty(len(specs), dtype=np.float64)

    for idx, spec in enumerate(specs):
        p_mean, p_std = _triangular_mean_and_std(spec)
        mode_vec[idx] = float(spec.mode)
        mean_vec[idx] = p_mean
        std_vec[idx] = p_std
        lower_vec[idx] = float(spec.lower)
        upper_vec[idx] = float(spec.upper)
        prior_records.append(
            {
                "name": spec.name,
                "lower": float(spec.lower),
                "mode": float(spec.mode),
                "upper": float(spec.upper),
                "prior_mean": p_mean,
                "prior_std": p_std,
            }
        )

    rng = np.random.default_rng(int(seed))
    rpts = [int(r) for r in start_rpt_cycles]
    if not rpts:
        raise ValueError("start_rpt_cycles must contain at least one RPT cycle.")

    anchor_cell = int(dev_cells[0])
    anchor_rpt = int(rpts[0])
    anchor_regime, anchor_action = MSCC_ACTION_REGIMES[1]
    validate_mscc_action(anchor_action)

    samples: list[dict[str, Any]] = [
        {
            "sample_index": 0,
            "sample_role": "anchor",
            "perturbed_param": None,
            "perturbed_param_index": None,
            "cell_id": anchor_cell,
            "start_rpt_cycle": anchor_rpt,
            "cycles_per_run": int(cycles_per_run),
            "action_regime": anchor_regime,
            "action": [float(v) for v in anchor_action],
            "theta_log10": [float(v) for v in mode_vec],
            "theta_tilde": [float(v) for v in ((mode_vec - mode_vec) / std_vec)],
        }
    ]

    sample_idx = 1
    for dim_idx, spec in enumerate(specs):
        plus_max = max(float(spec.upper - spec.mode), 0.0)
        minus_max = max(float(spec.mode - spec.lower), 0.0)
        step_raw = float(fd_step_tilde) * std_vec[dim_idx]
        step_plus = min(step_raw, 0.85 * plus_max)
        step_minus = min(step_raw, 0.85 * minus_max)
        for role, delta in (("fd_plus", step_plus), ("fd_minus", -step_minus)):
            theta = mode_vec.copy()
            theta[dim_idx] = float(np.clip(theta[dim_idx] + delta, spec.lower, spec.upper))
            samples.append(
                {
                    "sample_index": sample_idx,
                    "sample_role": role,
                    "perturbed_param": spec.name,
                    "perturbed_param_index": int(dim_idx),
                    "cell_id": anchor_cell,
                    "start_rpt_cycle": anchor_rpt,
                    "cycles_per_run": int(cycles_per_run),
                    "action_regime": anchor_regime,
                    "action": [float(v) for v in anchor_action],
                    "theta_log10": [float(v) for v in theta],
                    "theta_tilde": [float(v) for v in ((theta - mode_vec) / std_vec)],
                }
            )
            sample_idx += 1

    n_lhs = n_samples - len(samples)
    lhs_u = _latin_hypercube(n_lhs, len(specs), rng)
    for row_idx in range(n_lhs):
        theta = np.empty(len(specs), dtype=np.float64)
        for dim_idx, spec in enumerate(specs):
            theta[dim_idx] = float(
                _triangular_ppf(lhs_u[row_idx, dim_idx : dim_idx + 1], spec.lower, spec.mode, spec.upper)[0]
            )
        regime_name, base_action = MSCC_ACTION_REGIMES[row_idx % len(MSCC_ACTION_REGIMES)]
        jitter = rng.uniform(-0.04, 0.04, size=4)
        action = tuple(
            float(np.clip(base_action[k] + jitter[k], low, high))
            for k, (low, high) in enumerate(([0.5, 2.0], [0.5, 2.0], [0.5, 1.5], [0.5, 1.0]))
        )
        validate_mscc_action(action)
        cell_id = int(dev_cells[(row_idx + 1) % len(dev_cells)])
        rpt_cycle = int(rpts[row_idx % len(rpts)])
        samples.append(
            {
                "sample_index": sample_idx,
                "sample_role": "lhs_regime",
                "perturbed_param": None,
                "perturbed_param_index": None,
                "cell_id": cell_id,
                "start_rpt_cycle": rpt_cycle,
                "cycles_per_run": int(cycles_per_run),
                "action_regime": regime_name,
                "action": [float(v) for v in action],
                "theta_log10": [float(v) for v in theta],
                "theta_tilde": [float(v) for v in ((theta - mode_vec) / std_vec)],
            }
        )
        sample_idx += 1

    return {
        "schema_version": 1,
        "n_samples": int(n_samples),
        "seed": int(seed),
        "cycles_per_run": int(cycles_per_run),
        "parameter_order": list(PARAMETER_ORDER),
        "prior_specs": prior_records,
        "split_source": str(resolved_split),
        "prior_source": str(resolved_prior),
        "samples": samples,
    }


def _scan_oracle_keys(
    payload: Any,
    *,
    allow_top_level_strip: bool = False,
    allow_trajectory_ledger_strip: bool = False,
    path: str = "",
) -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            key_str = str(key)
            key_lower = key_str.lower()
            if allow_top_level_strip and key_str in _RAW_ENGINE_INTERNAL_STRIP_KEYS:
                continue
            if allow_trajectory_ledger_strip and key_str in _TRAJECTORY_STEP_LEDGER_STRIP_KEYS:
                continue
            if key_lower in FORBIDDEN_ORACLE_FIELDS or any(
                sub in key_lower for sub in _FORBIDDEN_ORACLE_SUBSTRINGS
            ):
                loc = f"{path}.{key_str}" if path else key_str
                raise ValueError(
                    f"Oracle field {loc!r} is forbidden in external MSCC observable extraction."
                )
            in_top_trajectory = allow_top_level_strip and key_str == "trajectory" and isinstance(value, (list, tuple))
            _scan_oracle_keys(
                value,
                allow_top_level_strip=False,
                allow_trajectory_ledger_strip=in_top_trajectory,
                path=f"{path}.{key_str}" if path else key_str,
            )
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            _scan_oracle_keys(
                item,
                allow_top_level_strip=False,
                allow_trajectory_ledger_strip=allow_trajectory_ledger_strip,
                path=f"{path}[{idx}]",
            )


def _trajectory_step_info(step: Mapping[str, Any]) -> tuple[str, str, str, float, Mapping[str, Any]]:
    sr = step.get("step_result")
    sr_map: Mapping[str, Any] = sr if isinstance(sr, Mapping) else {}
    control = str(step.get("control") or sr_map.get("control") or "").upper()
    phase = str(step.get("phase") or sr_map.get("phase") or "")
    term = str(step.get("termination_kind") or sr_map.get("termination_kind") or "")
    if "duration_s" in step and step["duration_s"] is not None:
        duration_s = max(float(step["duration_s"]), 0.0)
    elif "end_time_s" in sr_map and "start_time_s" in sr_map:
        duration_s = max(float(sr_map["end_time_s"]) - float(sr_map["start_time_s"]), 0.0)
    else:
        duration_s = 0.0
    return control, phase, term, duration_s, sr_map


def _extend_numeric_series(target: list[float], val: Any) -> None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isfinite(float(val)):
            target.append(float(val))
    elif isinstance(val, (list, tuple, np.ndarray)):
        for elem in val:
            if isinstance(elem, (int, float)) and not isinstance(elem, bool) and math.isfinite(float(elem)):
                target.append(float(elem))


def _detect_early_cv_triggered(record: Mapping[str, Any]) -> bool:
    if record.get("early_cv_triggered") is True:
        return True
    for step in record.get("trajectory", ()) or ():
        if not isinstance(step, Mapping):
            continue
        control, phase, term, _, _ = _trajectory_step_info(step)
        if (
            control == "CC"
            and "return_discharge" not in phase
            and term == "VoltageTermination"
            and "80" not in phase
        ):
            return True
    return False


def _cv_duration_from_record(record: Mapping[str, Any]) -> float:
    cv_s = 0.0
    for step in record.get("trajectory", ()) or ():
        if not isinstance(step, Mapping):
            continue
        control, phase, _, duration_s, _ = _trajectory_step_info(step)
        if control == "CV" and "return" not in phase.lower():
            cv_s += duration_s
    return float(cv_s)


def extract_mscc_external_observables(
    *,
    cycle_records: Sequence[Mapping[str, Any]],
    end_0p1c_diagnostic: Mapping[str, Any],
    start_capacity_ah: float,
) -> dict[str, float]:
    """Extract purely terminal-measurable observables (V, I, t, T, Ah) with zero oracle leakage."""
    if not cycle_records:
        raise ValueError("cycle_records must contain at least one completed MSCC cycle")

    clean_cycles: list[Mapping[str, Any]] = []
    for rec in cycle_records:
        _scan_oracle_keys(rec, allow_top_level_strip=True)
        clean_cycles.append(
            {k: v for k, v in rec.items() if k not in _RAW_ENGINE_INTERNAL_STRIP_KEYS}
        )
    _scan_oracle_keys(end_0p1c_diagnostic, allow_top_level_strip=True)

    charge_times = np.array([float(r["charge_time_s"]) for r in clean_cycles], dtype=np.float64)
    mscc_times = np.array(
        [float(r.get("mscc_charge_time_s", r["charge_time_s"])) for r in clean_cycles],
        dtype=np.float64,
    )
    return_times = np.array(
        [float(r.get("return_discharge_time_s", 0.0)) for r in clean_cycles],
        dtype=np.float64,
    )
    early_cv_flags = np.array(
        [1.0 if _detect_early_cv_triggered(r) else 0.0 for r in clean_cycles],
        dtype=np.float64,
    )
    cv_durations = np.array([_cv_duration_from_record(r) for r in clean_cycles], dtype=np.float64)
    cv_fracs = cv_durations / np.maximum(charge_times, 1e-6)

    max_voltages: list[float] = []
    min_return_voltages: list[float] = []
    max_temps: list[float] = []
    for r in clean_cycles:
        obs = r.get("observation") or {}
        traj = r.get("trajectory") or ()
        traj_v: list[float] = []
        traj_t: list[float] = []
        for s in traj:
            if not isinstance(s, Mapping):
                continue
            _, _, _, _, sr_map = _trajectory_step_info(s)
            _extend_numeric_series(traj_v, s.get("terminal_voltage_v"))
            _extend_numeric_series(traj_v, sr_map.get("terminal_voltage_v"))
            _extend_numeric_series(traj_t, s.get("temperature_k"))
            _extend_numeric_series(traj_t, sr_map.get("temperature_k"))
        _extend_numeric_series(traj_v, obs.get("terminal_voltage_v"))
        _extend_numeric_series(traj_t, obs.get("temperature_k"))
        max_voltages.append(max(traj_v) if traj_v else 4.2)
        min_return_voltages.append(float(obs.get("terminal_voltage_v", min(traj_v) if traj_v else 2.5)))
        max_temps.append(max(traj_t) if traj_t else 298.15)

    end_dis_cap = float(end_0p1c_diagnostic["discharge_capacity_ah"])
    if "charge_capacity_ah" in end_0p1c_diagnostic and end_0p1c_diagnostic["charge_capacity_ah"] is not None:
        end_chg_cap = float(end_0p1c_diagnostic["charge_capacity_ah"])
    else:
        chg_traj_caps: list[float] = []
        for seg in end_0p1c_diagnostic.get("trajectory", ()) or ():
            if not isinstance(seg, Mapping):
                continue
            _, phase, _, _, sr_map = _trajectory_step_info(seg)
            if "charge" in phase.lower() and "discharge" not in phase.lower():
                tcc = sr_map.get("throughput_capacity_change_ah")
                if isinstance(tcc, (list, tuple, np.ndarray)) and len(tcc) > 0:
                    chg_traj_caps.append(abs(float(tcc[-1])))
        if chg_traj_caps:
            end_chg_cap = float(sum(chg_traj_caps))
        elif end_0p1c_diagnostic.get("charge_time_s") is not None:
            end_chg_cap = 0.35 * float(end_0p1c_diagnostic["charge_time_s"]) / 3600.0
        else:
            end_chg_cap = end_dis_cap

    fade_ah = float(start_capacity_ah) - end_dis_cap
    qv_summary = end_0p1c_diagnostic.get("qv_summary") or {}
    if "mean_v" in qv_summary and "std_v" in qv_summary:
        end_qv_mean_v = float(qv_summary["mean_v"])
        end_qv_std_v = float(qv_summary["std_v"])
    elif qv_summary.get("model_encoded_qv"):
        encoded = np.asarray(qv_summary["model_encoded_qv"], dtype=np.float64)
        v_curve = 2.5 + 1.7 * encoded[:, 1]
        end_qv_mean_v = float(np.mean(v_curve))
        end_qv_std_v = float(np.std(v_curve))
    else:
        end_qv_mean_v = float(end_0p1c_diagnostic.get("end_qv_mean_v", 3.7))
        end_qv_std_v = float(end_0p1c_diagnostic.get("end_qv_std_v", 0.3))

    result = {
        "mean_charge_time_s": float(np.mean(charge_times)),
        "mean_mscc_charge_time_s": float(np.mean(mscc_times)),
        "mean_return_discharge_time_s": float(np.mean(return_times)),
        "early_cv_fraction": float(np.mean(early_cv_flags)),
        "cv_time_fraction": float(np.mean(cv_fracs)),
        "charge_time_drift_s": float(charge_times[-1] - charge_times[0]),
        "max_terminal_voltage_v": float(np.max(max_voltages)),
        "min_return_voltage_v": float(np.min(min_return_voltages)),
        "max_temperature_k": float(np.max(max_temps)),
        "end_discharge_capacity_ah": end_dis_cap,
        "end_charge_capacity_ah": end_chg_cap,
        "capacity_fade_ah": fade_ah,
        "end_qv_mean_v": end_qv_mean_v,
        "end_qv_std_v": end_qv_std_v,
    }
    return {name: result[name] for name in OBSERVABLE_NAMES}


def evaluate_mscc_7d_identifiability(
    sample_records: Sequence[Mapping[str, Any]],
    *,
    prior_specs: Sequence[Mapping[str, Any]],
    obs_noise_scales: Mapping[str, float] | None = None,
    mdh_baseline_snr: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Compute empirical Jacobian, Fisher matrix, SNR, CR bound ratio, and collinearity."""
    scales = dict(obs_noise_scales or DEFAULT_OBS_NOISE_SCALES)
    noise_vec = np.array([max(float(scales[name]), 1e-12) for name in OBSERVABLE_NAMES], dtype=np.float64)
    n_obs = len(OBSERVABLE_NAMES)
    n_params = len(prior_specs)
    param_names = [str(spec["name"]) for spec in prior_specs]

    completed = [
        rec
        for rec in sample_records
        if rec.get("status") == "completed" and rec.get("y_obs") is not None
    ]
    if not completed:
        raise ValueError("Cannot evaluate identifiability: zero completed samples with y_obs.")

    # Extract central finite-difference Jacobian columns where available, falling back to
    # regime-centered ridge regression across completed runs for any missing pair.
    jacobian = np.zeros((n_obs, n_params), dtype=np.float64)
    col_sources: list[str] = []

    fd_plus_by_idx: dict[int, Mapping[str, Any]] = {}
    fd_minus_by_idx: dict[int, Mapping[str, Any]] = {}
    for rec in completed:
        role = rec.get("sample_role")
        p_idx = rec.get("perturbed_param_index")
        if p_idx is None:
            continue
        if role == "fd_plus":
            fd_plus_by_idx[int(p_idx)] = rec
        elif role == "fd_minus":
            fd_minus_by_idx[int(p_idx)] = rec

    missing_dims: list[int] = []
    for j in range(n_params):
        if j in fd_plus_by_idx and j in fd_minus_by_idx:
            rec_p = fd_plus_by_idx[j]
            rec_m = fd_minus_by_idx[j]
            dt = float(rec_p["theta_tilde"][j]) - float(rec_m["theta_tilde"][j])
            if abs(dt) > 1e-12:
                yp = np.array([float(rec_p["y_obs"][name]) for name in OBSERVABLE_NAMES], dtype=np.float64)
                ym = np.array([float(rec_m["y_obs"][name]) for name in OBSERVABLE_NAMES], dtype=np.float64)
                jacobian[:, j] = (yp - ym) / dt
                col_sources.append("central_fd")
                continue
        missing_dims.append(j)
        col_sources.append("regime_residualized_lstsq")

    if missing_dims:
        by_regime: dict[str, list[Mapping[str, Any]]] = {}
        for rec in completed:
            by_regime.setdefault(str(rec.get("action_regime", "default")), []).append(rec)
        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        for group in by_regime.values():
            xs = np.array([rec["theta_tilde"] for rec in group], dtype=np.float64)
            ys = np.array(
                [[float(rec["y_obs"][name]) for name in OBSERVABLE_NAMES] for rec in group],
                dtype=np.float64,
            )
            x_rows.append(xs - np.mean(xs, axis=0, keepdims=True))
            y_rows.append(ys - np.mean(ys, axis=0, keepdims=True))
        x_mat = np.concatenate(x_rows, axis=0)
        y_mat = np.concatenate(y_rows, axis=0)
        beta = np.linalg.solve(x_mat.T @ x_mat + 1e-6 * np.eye(n_params), x_mat.T @ y_mat)
        for j in missing_dims:
            jacobian[:, j] = beta[j, :]

    inv_var = 1.0 / (noise_vec * noise_vec)
    fisher = jacobian.T @ (inv_var[:, None] * jacobian)
    fisher = 0.5 * (fisher + fisher.T)

    evals = np.linalg.eigvalsh(fisher)
    lam_max = float(max(evals[-1], 0.0))
    lam_min = float(max(evals[0], 0.0))
    condition_number = float(lam_max / max(lam_min, 1e-12))

    # Collinearity matrix from Fisher normalization
    diag_f = np.maximum(np.diag(fisher), 0.0)
    denom = np.sqrt(np.outer(np.maximum(diag_f, 1e-30), np.maximum(diag_f, 1e-30)))
    collinearity = fisher / denom
    offdiag_mask = ~np.eye(n_params, dtype=bool)
    max_abs_collinearity = float(np.max(np.abs(collinearity[offdiag_mask]))) if n_params > 1 else 0.0

    # Regularized CR inverse (in normalized prior units where sigma_prior == 1) and prior-posterior covariance.
    cr_cov = np.linalg.inv(fisher + 1e-9 * np.eye(n_params))
    post_cov = np.linalg.inv(fisher + np.eye(n_params))
    cr_ratios = np.sqrt(np.maximum(np.diag(cr_cov), 0.0))
    post_ratios = np.sqrt(np.maximum(np.diag(post_cov), 0.0))
    snrs = np.sqrt(diag_f)

    per_param: list[dict[str, Any]] = []
    for j, name in enumerate(param_names):
        entry: dict[str, Any] = {
            "name": name,
            "jacobian_source": col_sources[j],
            "fisher_diag": float(diag_f[j]),
            "snr": float(snrs[j]),
            "cr_bound_prior_ratio": float(cr_ratios[j]),
            "posterior_prior_std_ratio": float(post_ratios[j]),
        }
        if mdh_baseline_snr is not None and name in mdh_baseline_snr:
            base = max(float(mdh_baseline_snr[name]), 1e-12)
            entry["snr_gain_vs_mdh"] = float(snrs[j] / base)
        per_param.append(entry)

    return {
        "sensitivity_ruler_only": True,
        "observable_names": list(OBSERVABLE_NAMES),
        "obs_noise_scales": {name: float(scales[name]) for name in OBSERVABLE_NAMES},
        "n_completed_used": int(len(completed)),
        "jacobian": jacobian.tolist(),
        "fisher_matrix": fisher.tolist(),
        "collinearity_matrix": collinearity.tolist(),
        "eigenvalues": [float(v) for v in evals],
        "condition_number": condition_number,
        "max_abs_offdiag_collinearity": max_abs_collinearity,
        "per_parameter": per_param,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def _discover_available_dev_cells(
    *,
    split_path: Path,
    results_dir: Path,
    start_rpt_cycle: int = 200,
) -> list[int]:
    from mscc_simulation.arbitrary_rpt_runner import resolve_endpoint_checkpoint_path

    available: list[int] = []
    for cid in _load_development_cell_ids(split_path):
        try:
            resolve_endpoint_checkpoint_path(
                results_dir=results_dir,
                cell_id=cid,
                start_rpt_cycle=start_rpt_cycle,
                checkpoint_path=None,
            )
            available.append(cid)
        except FileNotFoundError:
            continue
    return available


def _load_interval_protocol_history(
    *,
    cell_id: int,
    start_rpt_cycle: int,
    end_rpt_cycle: int,
    results_dir: Path,
) -> str:
    from mscc_simulation.arbitrary_rpt_runner import DEFAULT_INTERVAL_INDEX_RELATIVE

    idx_path = (results_dir / DEFAULT_INTERVAL_INDEX_RELATIVE).resolve()
    if not idx_path.is_file():
        raise FileNotFoundError(f"interval_index.json not found: {idx_path}")
    payload = json.loads(idx_path.read_text(encoding="utf-8"))
    target_key = (int(cell_id), int(start_rpt_cycle), int(end_rpt_cycle))
    for row in payload.get("intervals", ()):
        if (
            row.get("cell_id"),
            row.get("start_rpt_cycle"),
            row.get("end_rpt_cycle"),
        ) == target_key:
            history = row.get("protocol_history") or (row.get("protocol") or {}).get("protocol_history")
            if not isinstance(history, str) or not history:
                raise ValueError(f"interval {target_key} lacks protocol_history in {idx_path}")
            return history
    raise KeyError(f"interval {target_key} not found in {idx_path}")


def _default_real_engine_builder(
    sample: Mapping[str, Any],
    *,
    data_dir: Path,
    results_dir: Path,
    simulation_config_path: Path,
    eleven_d_prior_config_path: Path,
) -> Any:
    """Build and prepare a real JouleMj1MSCCEngine for one precheck/Track-A sample (Mode A or B)."""
    from mscc_simulation.arbitrary_rpt_runner import (
        _build_default_target_assembler,
        build_mode_b_cold_qv_target,
        load_observation_qv,
        resolve_endpoint_checkpoint_path,
    )
    from mscc_simulation.endpoint_continuation import _default_chain_runner
    from mscc_simulation.endpoint_initial_state import run_bol_rpt_and_prepare
    from mscc_simulation.endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )

    cell_id = int(sample["cell_id"])
    start_rpt = int(sample["start_rpt_cycle"])
    end_rpt = int(sample.get("end_rpt_cycle", start_rpt + 100))
    requested_11d_source = str(sample.get("eleven_d_source", "conditional_sbi"))
    explicit_ckpt = sample.get("checkpoint_path")
    protocol_history = sample.get("protocol_history") or _load_interval_protocol_history(
        cell_id=cell_id,
        start_rpt_cycle=start_rpt,
        end_rpt_cycle=end_rpt,
        results_dir=results_dir,
    )
    seven_d_role = (
        "feasibility_seed" if sample.get("sample_role") == "anchor" else "explicit_prior_draw"
    )
    seven_d_info = {
        "seven_d_log10": list(sample["theta_log10"]),
        "seven_d_role": seven_d_role,
        "seven_d_mode": "precheck_design_point",
        "posterior_mean_role": "precheck_design_point",
        "num_samples": 1,
        "seed": int(sample["sample_index"]),
    }

    if explicit_ckpt is None and requested_11d_source == "snapshot_0p1c":
        obs_qv_raw = sample.get("start_observation_qv")
        obs_qv = (
            np.asarray(obs_qv_raw, dtype=np.float32)
            if obs_qv_raw is not None
            else load_observation_qv(data_dir, cell_id=cell_id, rpt_cycle=start_rpt)
        )
        info_11d = sample.get("eleven_d_info")
        if info_11d is None or "sampling_coordinates_11d" not in info_11d:
            from identification_11d.endpoint_shared import infer_snapshot_11d_from_qv

            info_11d = infer_snapshot_11d_from_qv(
                observation_qv=obs_qv,
                model_dir=sample.get("eleven_d_model_dir"),
                prior_config_path=eleven_d_prior_config_path,
                seed=int(sample["sample_index"]) + 1106,
            )
        target, mode_b_bundle = build_mode_b_cold_qv_target(
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            end_rpt_cycle=end_rpt,
            protocol_history=protocol_history,
            start_observation_qv=obs_qv,
            eleven_d_coords=info_11d["sampling_coordinates_11d"],
            eleven_d_meta=info_11d,
            seven_d_info=seven_d_info,
            seven_d_source="track_a",
            simulation_config_path=simulation_config_path,
            prior_config_path=eleven_d_prior_config_path,
            data_dir=data_dir,
        )
        workflow = run_bol_rpt_and_prepare(
            cell_id=cell_id,
            rpt_cycle=start_rpt,
            reference=mode_b_bundle["reference"],
            observation_qv=obs_qv,
            candidate=mode_b_bundle["candidate"],
            boundary=mode_b_bundle["boundary"],
            handoff=mode_b_bundle["handoff"],
            mechanical_lam_increment_mol=0.0,
            rpt_run_kwargs=target.rpt_run_kwargs,
            engine_kwargs=target.engine_kwargs,
        )
    else:
        resolved_ckpt = resolve_endpoint_checkpoint_path(
            results_dir=results_dir,
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            checkpoint_path=explicit_ckpt,
        )
        checkpoint = load_endpoint_checkpoint(resolved_ckpt)
        context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
        assemble_fn, _ = _build_default_target_assembler(
            root=PROJECT_ROOT,
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=simulation_config_path,
            prior_config_path=eleven_d_prior_config_path,
            cell_id=cell_id,
            start_rpt_cycle=start_rpt,
            end_rpt_cycle=end_rpt,
            protocol_history=protocol_history,
            seven_d_info=seven_d_info,
            eleven_d_source=requested_11d_source,
            eleven_d_model_dir=sample.get("eleven_d_model_dir"),
            eleven_d_info=sample.get("eleven_d_info"),
            start_observation_qv=sample.get("start_observation_qv"),
            context=context,
        )
        target = assemble_fn(checkpoint, context)
        workflow = _default_chain_runner(
            target.request,
            forward=target.forward,
            accessible_fraction=target.accessible_fraction,
            reference=target.reference,
            rpt_run_kwargs=dict(target.rpt_run_kwargs),
            engine_kwargs=dict(target.engine_kwargs),
        )
    if workflow.get("status") != "completed":
        raise RuntimeError(
            f"RPT tail preparation failed for cell {cell_id} RPT{start_rpt}: "
            f"{workflow.get('failure_message') or workflow.get('status')}"
        )
    engine = workflow.get("engine")
    if engine is None:
        raise RuntimeError(f"RPT tail completed without an MSCC engine for cell {cell_id}")
    prepared = engine.prepare_from_rpt_endpoint()
    if getattr(prepared, "status", None) != "completed":
        raise RuntimeError(
            f"0.5C preparation failed for cell {cell_id}: "
            f"{getattr(prepared, 'failure_message', getattr(prepared, 'status', 'failed'))}"
        )
    return engine


def _resolve_precheck_paths_and_cells(
    *,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    split_path: str | Path | None = None,
    discover_dev_cells: bool = True,
    candidate_cell_ids: Sequence[int] | None = None,
    require_dev_checkpoints: bool = False,
) -> tuple[Path, Path, Path, Path, Path, Path, list[int] | None]:
    resolved_data = Path(data_dir or data_root()).expanduser().resolve()
    resolved_results = Path(results_dir or results_root()).expanduser().resolve()
    resolved_sim_cfg = Path(
        simulation_config_path or (PROJECT_ROOT / "configs" / "mscc_simulation.json")
    ).resolve()
    resolved_prior_cfg = Path(prior_config_path or DEFAULT_PRIOR_PATH).resolve()
    resolved_11d_prior_cfg = Path(
        eleven_d_prior_config_path or (PROJECT_ROOT / "configs" / "sbi_0p1c_prior.json")
    ).resolve()
    resolved_split = Path(split_path or DEFAULT_SPLIT_PATH).resolve()

    resolved_cells = [int(c) for c in candidate_cell_ids] if candidate_cell_ids is not None else None
    if resolved_cells is None and discover_dev_cells:
        discovered = _discover_available_dev_cells(
            split_path=resolved_split,
            results_dir=resolved_results,
            start_rpt_cycle=200,
        )
        if discovered:
            resolved_cells = discovered
        elif require_dev_checkpoints:
            raise FileNotFoundError(
                f"No saved RPT200 native endpoint checkpoints found for development cells under {resolved_results}"
            )
    return (
        resolved_data,
        resolved_results,
        resolved_sim_cfg,
        resolved_prior_cfg,
        resolved_11d_prior_cfg,
        resolved_split,
        resolved_cells,
    )


def _execute_precheck_sample(
    sample: Mapping[str, Any],
    *,
    builder: Callable[[Mapping[str, Any]], Any],
    cycles_per_run: int,
) -> dict[str, Any]:
    action = sample["action"]
    try:
        engine = builder(sample)
        cycle_records: list[dict[str, Any]] = []
        terminal_status = "completed"
        terminal_reason = "completed"
        for _ in range(cycles_per_run):
            raw_res = engine.run_cycle(action)
            rec = raw_res.as_record() if hasattr(raw_res, "as_record") else dict(raw_res)
            cycle_records.append(rec)
            if rec.get("status") != "completed":
                terminal_status = str(rec.get("status", "solver_failure"))
                terminal_reason = str(rec.get("terminal_reason", "cycle_failed"))
                break

        early_cv_any = any(_detect_early_cv_triggered(r) for r in cycle_records)

        y_obs: dict[str, float] | None = None
        if terminal_status == "completed":
            diag = engine.run_0p1c_capacity_qv_diagnostic()
            if diag.get("status", "completed") != "completed":
                terminal_status = str(diag.get("status", "solver_failure"))
                terminal_reason = str(diag.get("terminal_reason", "diagnostic_failed"))
            else:
                y_obs = extract_mscc_external_observables(
                    cycle_records=cycle_records,
                    end_0p1c_diagnostic=diag,
                    start_capacity_ah=float(
                        getattr(engine, "_baseline_0p1c_discharge_capacity_ah", None)
                        or getattr(engine, "_zero_anchor_discharge_capacity_ah", 3.5)
                        or 3.5
                    ),
                )
    except Exception as exc:
        terminal_status = "exception"
        terminal_reason = f"{type(exc).__name__}: {exc}"
        early_cv_any = False
        y_obs = None

    return {
        "sample_index": int(sample["sample_index"]),
        "sample_role": sample["sample_role"],
        "perturbed_param": sample["perturbed_param"],
        "perturbed_param_index": sample["perturbed_param_index"],
        "cell_id": int(sample["cell_id"]),
        "start_rpt_cycle": int(sample["start_rpt_cycle"]),
        "action_regime": sample["action_regime"],
        "action": list(sample["action"]),
        "theta_log10": list(sample["theta_log10"]),
        "theta_tilde": list(sample["theta_tilde"]),
        "status": terminal_status,
        "terminal_reason": terminal_reason,
        "early_cv_triggered": bool(early_cv_any),
        "y_obs": y_obs,
    }


def _assemble_precheck_report(
    *,
    design: Mapping[str, Any],
    sample_records: list[dict[str, Any]],
    obs_noise_scales: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    early_cv_count = 0
    for rec in sample_records:
        status_key = str(rec["status"])
        status_counts[status_key] = status_counts.get(status_key, 0) + 1
        if rec.get("early_cv_triggered"):
            early_cv_count += 1

    identifiability = evaluate_mscc_7d_identifiability(
        sample_records,
        prior_specs=design["prior_specs"],
        obs_noise_scales=obs_noise_scales,
    )
    completed_count = int(status_counts.get("completed", 0))
    total_count = int(len(sample_records))
    counts = {
        "total": total_count,
        "completed": completed_count,
        "completion_rate": float(completed_count / max(total_count, 1)),
        "early_cv_triggered": int(early_cv_count),
        "early_cv_rate": float(early_cv_count / max(total_count, 1)),
        **status_counts,
    }
    return {
        "schema_version": 1,
        "purpose": "mscc_7d_identifiability_precheck",
        "counts": counts,
        "identifiability": identifiability,
        "design_metadata": {
            "n_samples": design["n_samples"],
            "seed": design["seed"],
            "cycles_per_run": design["cycles_per_run"],
            "parameter_order": design["parameter_order"],
            "split_source": design["split_source"],
            "prior_source": design["prior_source"],
        },
        "sample_records": sample_records,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def prepare_mscc_7d_precheck_design(
    *,
    n_samples: int = 40,
    cycles_per_run: int = 5,
    seed: int = 2026,
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    split_path: str | Path | None = None,
    discover_dev_cells: bool = True,
    candidate_cell_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Generate and persist ``precheck_design.json`` for sharded 1-CPU array execution."""
    out_path = Path(output_dir).expanduser().resolve()
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing precheck output directory: {out_path}")

    (
        _resolved_data,
        _resolved_results,
        _resolved_sim_cfg,
        resolved_prior_cfg,
        _resolved_11d_prior_cfg,
        resolved_split,
        resolved_cells,
    ) = _resolve_precheck_paths_and_cells(
        data_dir=data_dir,
        results_dir=results_dir,
        simulation_config_path=simulation_config_path,
        prior_config_path=prior_config_path,
        eleven_d_prior_config_path=eleven_d_prior_config_path,
        split_path=split_path,
        discover_dev_cells=discover_dev_cells,
        candidate_cell_ids=candidate_cell_ids,
        require_dev_checkpoints=discover_dev_cells,
    )
    design = generate_mscc_7d_precheck_design(
        n_samples=n_samples,
        seed=seed,
        cycles_per_run=cycles_per_run,
        split_path=resolved_split,
        prior_path=resolved_prior_cfg,
        candidate_cell_ids=resolved_cells,
    )
    out_path.mkdir(parents=True, exist_ok=False)
    (out_path / "samples").mkdir(parents=True, exist_ok=True)
    write_json_atomic(out_path / "precheck_design.json", design)
    return {
        "status": "design_prepared",
        "n_samples": design["n_samples"],
        "cycles_per_run": design["cycles_per_run"],
        "candidate_cell_ids": sorted({int(s["cell_id"]) for s in design["samples"]}),
        "output_dir": str(out_path),
        "design_path": str(out_path / "precheck_design.json"),
        "parameter_order": design["parameter_order"],
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }


def run_mscc_7d_precheck_sample(
    *,
    output_dir: str | Path,
    sample_index: int,
    engine_builder: Callable[[Mapping[str, Any]], Any] | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute one precheck design sample inside an isolated 1-CPU worker and save JSON."""
    if isinstance(sample_index, bool) or not isinstance(sample_index, int):
        raise ValueError(f"sample_index must be an integer, got {sample_index!r}")
    out_path = Path(output_dir).expanduser().resolve()
    design_path = out_path / "precheck_design.json"
    if not design_path.is_file():
        raise FileNotFoundError(f"Prepared design not found: {design_path}")
    design = json.loads(design_path.read_text(encoding="utf-8"))
    samples = design["samples"]
    if sample_index < 0 or sample_index >= len(samples):
        raise IndexError(f"sample_index {sample_index} out of range [0, {len(samples) - 1}]")

    sample_out = out_path / "samples" / f"sample_{sample_index:03d}.json"
    if sample_out.exists():
        raise FileExistsError(f"Refusing to overwrite existing sample record: {sample_out}")

    resolved_data, resolved_results, resolved_sim_cfg, _, resolved_11d_prior_cfg, _, _ = (
        _resolve_precheck_paths_and_cells(
            data_dir=data_dir,
            results_dir=results_dir,
            simulation_config_path=simulation_config_path,
            eleven_d_prior_config_path=eleven_d_prior_config_path,
            discover_dev_cells=False,
        )
    )
    builder = engine_builder or (
        lambda sample: _default_real_engine_builder(
            sample,
            data_dir=resolved_data,
            results_dir=resolved_results,
            simulation_config_path=resolved_sim_cfg,
            eleven_d_prior_config_path=resolved_11d_prior_cfg,
        )
    )
    sample = samples[sample_index]
    cycles_per_run = int(sample.get("cycles_per_run", design["cycles_per_run"]))
    record = _execute_precheck_sample(sample, builder=builder, cycles_per_run=cycles_per_run)
    write_json_atomic(sample_out, record)
    return record


def aggregate_mscc_7d_precheck(
    *,
    output_dir: str | Path,
    obs_noise_scales: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Assemble all completed sharded sample records into final precheck outputs."""
    out_path = Path(output_dir).expanduser().resolve()
    design_path = out_path / "precheck_design.json"
    if not design_path.is_file():
        raise FileNotFoundError(f"Prepared design not found: {design_path}")
    samples_json = out_path / "precheck_samples.json"
    summary_json = out_path / "precheck_summary.json"
    if samples_json.exists() or summary_json.exists():
        raise FileExistsError(f"Refusing to overwrite existing aggregated precheck files in: {out_path}")

    design = json.loads(design_path.read_text(encoding="utf-8"))
    n_samples = int(design["n_samples"])
    samples_dir = out_path / "samples"
    missing = [
        idx
        for idx in range(n_samples)
        if not (samples_dir / f"sample_{idx:03d}.json").is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing sharded precheck sample records ({len(missing)}/{n_samples}): {missing}"
        )

    sample_records = [
        json.loads((samples_dir / f"sample_{idx:03d}.json").read_text(encoding="utf-8"))
        for idx in range(n_samples)
    ]
    report = _assemble_precheck_report(
        design=design,
        sample_records=sample_records,
        obs_noise_scales=obs_noise_scales,
    )
    write_json_atomic(samples_json, sample_records)
    write_json_atomic(summary_json, report)
    return report


def run_mscc_7d_precheck(
    *,
    n_samples: int = 40,
    cycles_per_run: int = 5,
    seed: int = 2026,
    output_dir: str | Path,
    engine_builder: Callable[[Mapping[str, Any]], Any] | None = None,
    obs_noise_scales: Mapping[str, float] | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    split_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the 30-50 sample MSCC 7D identifiability precheck."""
    out_path = Path(output_dir).expanduser().resolve()
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing precheck output directory: {out_path}")

    (
        resolved_data,
        resolved_results,
        resolved_sim_cfg,
        resolved_prior_cfg,
        resolved_11d_prior_cfg,
        resolved_split,
        candidate_cell_ids,
    ) = _resolve_precheck_paths_and_cells(
        data_dir=data_dir,
        results_dir=results_dir,
        simulation_config_path=simulation_config_path,
        prior_config_path=prior_config_path,
        eleven_d_prior_config_path=eleven_d_prior_config_path,
        split_path=split_path,
        discover_dev_cells=(engine_builder is None),
        require_dev_checkpoints=(engine_builder is None and not dry_run),
    )

    design = generate_mscc_7d_precheck_design(
        n_samples=n_samples,
        seed=seed,
        cycles_per_run=cycles_per_run,
        split_path=resolved_split,
        prior_path=resolved_prior_cfg,
        candidate_cell_ids=candidate_cell_ids,
    )
    if dry_run:
        return {
            "status": "dry_run_ready",
            "n_samples": design["n_samples"],
            "cycles_per_run": design["cycles_per_run"],
            "candidate_cell_ids": sorted({int(s["cell_id"]) for s in design["samples"]}),
            "output_dir": str(out_path),
            "parameter_order": design["parameter_order"],
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    out_path.mkdir(parents=True, exist_ok=False)

    builder = engine_builder or (
        lambda sample: _default_real_engine_builder(
            sample,
            data_dir=resolved_data,
            results_dir=resolved_results,
            simulation_config_path=resolved_sim_cfg,
            eleven_d_prior_config_path=resolved_11d_prior_cfg,
        )
    )

    sample_records = [
        _execute_precheck_sample(sample, builder=builder, cycles_per_run=cycles_per_run)
        for sample in design["samples"]
    ]
    report = _assemble_precheck_report(
        design=design,
        sample_records=sample_records,
        obs_noise_scales=obs_noise_scales,
    )
    write_json_atomic(out_path / "precheck_samples.json", sample_records)
    write_json_atomic(out_path / "precheck_summary.json", report)
    return report
