"""RPT-gated multi-interval closed-loop MSCC orchestrator (Issue #29).

Implements the explicit end-to-end causal chain across adjacent RPT horizons
(e.g., ``RPT200 -> RPT300 -> RPT400``):

1. Conditional 11D inference on the active native ``NativeEndpointContext`` and
   0.1C ``(100, 2)`` Q-V observation (enforcing ``EndpointConditionUnsupported``
   with zero silent fallback).
2. Track A 7D effective parameterization (SEI-2D identifiable subspace posterior
   paired with uncontracted 5D weak coordinates).
3. Twin nominal MSCC forward continuation + strict two-mode nominal RPT and
   next-endpoint native checkpoint export (``full_rpt_protocol_complete``).
4. Track A ensemble execution conditioned on Twin's own 11D coordinates and
   Twin's warm-loaded native checkpoint (never reading legacy M/D/H artifacts).
5. Strict RPT update gate blocking ``surrogate`` or incomplete-RPT updates.
6. Gate-passed dual update: Track A SEI-2D + 9D ``TwinEstimator`` assimilation
   followed by conditional 11D re-identification on Twin's newly exported
   ``end_rpt`` native checkpoint and rolling handoff into the next interval.

Honest limitations preserved throughout:
- ``noise_calibrated_from_hardware = False``
- ``noise_scales_version = "uncalibrated_fisher_ruler_fallback"``
- ``track_b_status = "frozen"``
- ``parameter_truth_available = False``
- ``verdict_emitted = False``
- ``scientific_acceptance = False``
- ``source_matched = False``
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from identification_11d.endpoint_condition import EndpointConditionUnsupported
from project_paths import PROJECT_ROOT, data_root, results_root
from twin.posterior import _validate_real_observation_source

VALID_OBSERVATION_QV_SOURCES: tuple[str, ...] = (
    "p2d_anchor_nominal_rpt",
    "hardware_0p1c",
    "explicit",
)
VALID_INITIAL_CHECKPOINT_MODES: tuple[str, ...] = (
    "auto",
    "native_checkpoint",
    "cold_qv",
)
VALID_TERMINAL_UNSUPPORTED_11D_POLICIES: tuple[str, ...] = (
    "strict",
    "snapshot_0p1c",
)
DEFAULT_ANCHOR_ACTION: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.75)
DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE = "model/11D/endpoint_sbi_multi_rpt_deepened"


class ClosedLoopRPTGateError(RuntimeError):
    """Raised when an RPT update gate rejects incomplete or non-real evidence."""


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Mapping):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def load_lg_mj1_real_rpt_trajectory(
    *,
    cell_id: int,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load real LG MJ1 RPT0 retention scalar + RPT100..500 0.1C Q-V observations."""
    cid = int(cell_id)
    if cid <= 0:
        raise ValueError(f"cell_id must be positive, got {cid!r}")
    data_path = Path(data_dir or data_root()).expanduser().resolve()

    protocol_history: str | None = None
    retention_caps: dict[int, float] = {}
    ret_rpt_path = data_path / "LG_MJ1/raw/retention/Retention_RPT.csv"
    if ret_rpt_path.is_file():
        with ret_rpt_path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        if len(rows) >= 8:
            header = [cell.strip() for cell in rows[0]]
            if str(cid) in header:
                col_idx = header.index(str(cid))
                protocol_history = rows[1][col_idx].strip()
                for row_idx, rpt_cycle in enumerate((0, 100, 200, 300, 400, 500), start=2):
                    if row_idx < len(rows) and rows[row_idx][col_idx].strip():
                        retention_caps[rpt_cycle] = float(rows[row_idx][col_idx])

    records_path = data_path / "LG_MJ1/observations/records.csv"
    source_members: dict[int, str] = {}
    quality_notes: dict[int, Any] = {}
    if records_path.is_file():
        with records_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["cell_id"]) == cid:
                    rpt = int(row["nominal_checkpoint_cycles"])
                    source_members[rpt] = str(row["source_member"])
                    quality_notes[rpt] = json.loads(row["quality_notes"])
                    if protocol_history is None:
                        parts = Path(row["source_member"]).parts
                        if parts and len(parts[0]) == 5 and all(ch in ("M", "D", "H") for ch in parts[0]):
                            protocol_history = parts[0]

    from mscc_simulation.arbitrary_rpt_runner import load_observation_qv

    rpts: dict[int, dict[str, Any]] = {}
    if 0 in retention_caps:
        rpts[0] = {
            "rpt_cycle": 0,
            "capacity_ah": float(retention_caps[0]),
            "nominal_soh": float(retention_caps[0]) / 3.5,
            "has_qv_curve": False,
            "source": str(ret_rpt_path),
            "note": "fresh_retention_scalar_only_no_0p1c_qv",
        }
    for rpt in (100, 200, 300, 400, 500):
        obs_dir = data_path / f"LG_MJ1/observations/cell_{cid}/rpt_{rpt}"
        qv_path = obs_dir / "observation_qv.npy"
        report_path = obs_dir / "report.json"
        if not qv_path.is_file():
            continue
        qv_arr = load_observation_qv(data_path, cell_id=cid, rpt_cycle=rpt)
        cap_from_qv = float(qv_arr[-1, 0]) * 3.5
        report_meta = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
        cap_report = report_meta.get("endpoint_capacity_ah")
        if protocol_history is None and report_meta.get("protocol_provenance", {}).get("history_code"):
            protocol_history = str(report_meta["protocol_provenance"]["history_code"])
        cap_val = float(cap_report) if cap_report is not None else cap_from_qv
        if abs(cap_val - cap_from_qv) > 1e-4:
            raise ValueError(
                f"cell {cid} RPT{rpt}: qv end capacity {cap_from_qv:.6f} != report capacity {cap_val:.6f}"
            )
        rpts[rpt] = {
            "rpt_cycle": rpt,
            "capacity_ah": cap_val,
            "retention_rpt_capacity_ah": retention_caps.get(rpt),
            "nominal_soh": cap_val / 3.5,
            "has_qv_curve": True,
            "observation_qv_path": str(qv_path),
            "report_path": str(report_path) if report_path.is_file() else None,
            "source_member": source_members.get(rpt, report_meta.get("source_member")),
            "quality_notes": quality_notes.get(rpt, report_meta.get("quality_notes", [])),
        }
    return {
        "cell_id": cid,
        "protocol_history": protocol_history,
        "rpts": rpts,
    }


def build_lg_mj1_hardware_interval_observations(
    *,
    cell_id: int,
    rpt_cycles: Sequence[int],
    data_dir: str | Path | None = None,
    start_observation_qv: Any | None = None,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Build real LG MJ1 0.1C RPT observations per interval without fabricating MSCC telemetry."""
    from mscc_simulation.arbitrary_rpt_runner import load_observation_qv

    cycles = _validate_rpt_sequence(rpt_cycles)
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    traj = load_lg_mj1_real_rpt_trajectory(cell_id=int(cell_id), data_dir=data_path)
    rpts_meta = traj["rpts"]

    if int(cycles[0]) == 0 and start_observation_qv is None:
        raise ValueError(
            "LG MJ1 lacks fresh (RPT0) 0.1C Q-V curves; pass explicit start_observation_qv "
            "when starting at RPT0, or start at RPT100/200/300/400."
        )

    out: dict[tuple[int, int], dict[str, Any]] = {}
    for start_rpt, end_rpt in zip(cycles[:-1], cycles[1:]):
        if int(end_rpt) not in (100, 200, 300, 400, 500):
            raise ValueError(
                f"LG MJ1 hardware observations only cover end_rpt in (100..500), got {end_rpt!r}"
            )
        if int(end_rpt) not in rpts_meta or not rpts_meta[int(end_rpt)].get("has_qv_curve"):
            raise FileNotFoundError(
                f"missing LG MJ1 real 0.1C Q-V observation for cell {cell_id} RPT{end_rpt}"
            )
        end_qv = load_observation_qv(data_path, cell_id=int(cell_id), rpt_cycle=int(end_rpt))
        end_cap_ah = float(rpts_meta[int(end_rpt)]["capacity_ah"])
        if int(start_rpt) == 0:
            if start_observation_qv is not None:
                start_cap_ah = float(np.asarray(start_observation_qv, dtype=np.float32)[-1, 0]) * 3.5
            else:
                start_cap_ah = float(rpts_meta[0]["capacity_ah"])
        elif int(start_rpt) in rpts_meta:
            start_cap_ah = float(rpts_meta[int(start_rpt)]["capacity_ah"])
        else:
            start_qv = load_observation_qv(data_path, cell_id=int(cell_id), rpt_cycle=int(start_rpt))
            start_cap_ah = float(start_qv[-1, 0]) * 3.5

        # Strictly real hardware observables only: 0.1C end capacity & 0.1C Q-V curve.
        # No fabricated MSCC charge times, CV fractions, or uncalibrated LLI/LAM/R.
        out[(int(start_rpt), int(end_rpt))] = {
            "observation_source": "real_rpt",
            "full_rpt_protocol_complete": True,
            "start_capacity_ah": float(start_cap_ah),
            "end_discharge_capacity_ah": float(end_cap_ah),
            "end_observation_qv": end_qv,
            "end_qv_mask": True,
            "active_observables": ["end_discharge_capacity_ah"],
            "observables": {"end_discharge_capacity_ah": float(end_cap_ah)},
            "observed_p2d_state": {"soh": float(100.0 * end_cap_ah / 3.5)},
            "observed_p2d_std": {"soh": 0.25},
        }
    return out


def build_lg_mj1_mdh_interval_action_schedule(
    *,
    cell_id: int,
    rpt_cycles: Sequence[int],
    cycles_per_interval: int | Sequence[int] | None = None,
    data_dir: str | Path | None = None,
) -> tuple[list[list[list[float]]], list[dict[str, Any]]]:
    """Rewrite a real LG MJ1 cell's M/D/H protocol history onto per-interval MSCC schedules."""
    from mscc_simulation.mscc_protocol import mdh_to_mscc_action

    cycles = _validate_rpt_sequence(rpt_cycles)
    pairs = list(zip(cycles[:-1], cycles[1:]))
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    traj = load_lg_mj1_real_rpt_trajectory(cell_id=int(cell_id), data_dir=data_path)
    history = traj.get("protocol_history")
    if not isinstance(history, str) or len(history) != 5 or any(ch not in ("M", "D", "H") for ch in history):
        raise ValueError(
            f"cannot resolve 5-stage LG MJ1 M/D/H protocol_history for cell {cell_id}: {history!r}"
        )

    if isinstance(cycles_per_interval, (list, tuple)):
        if len(cycles_per_interval) != len(pairs):
            raise ValueError(
                f"cycles_per_interval length {len(cycles_per_interval)} != {len(pairs)}"
            )
        counts = [int(v) for v in cycles_per_interval]
    elif cycles_per_interval is None:
        counts = [int(b - a) for a, b in pairs]
    else:
        counts = [int(cycles_per_interval)] * len(pairs)

    schedules: list[list[list[float]]] = []
    rewrites: list[dict[str, Any]] = []
    for (start_rpt, end_rpt), count in zip(pairs, counts, strict=True):
        if int(end_rpt) > 500 or int(end_rpt) - int(start_rpt) > 100 or (int(start_rpt) // 100 != (int(end_rpt) - 1) // 100):
            raise ValueError(
                f"interval ({start_rpt}, {end_rpt}) cannot be mapped cleanly to a single LG MJ1 protocol block in {history!r}"
            )
        stage_idx = int(end_rpt) // 100 - 1
        code = history[stage_idx]
        act, meta = mdh_to_mscc_action(code)
        schedules.append([list(act) for _ in range(int(count))])
        rewrites.append(
            {
                "interval": [int(start_rpt), int(end_rpt)],
                "stage_index": int(stage_idx + 1),
                "cycles": int(count),
                "protocol_history": history,
                **meta,
            }
        )
    return schedules, rewrites


def _extract_start_0p1c_capacity_ah(
    fwd_summary: Mapping[str, Any],
    *,
    fwd_dir: Path,
    start_rpt: int,
) -> float | None:
    tail_path = fwd_dir / f"rpt{int(start_rpt)}_tail.json"
    if tail_path.is_file():
        tail_payload = json.loads(tail_path.read_text(encoding="utf-8"))
        qv_diag = tail_payload.get("qv_diagnostic")
        if isinstance(qv_diag, Mapping) and qv_diag.get("model_capacity_ah") is not None:
            return float(qv_diag["model_capacity_ah"])
        if tail_payload.get("anchor_delta_capacity_ah") is not None:
            return float(tail_payload["anchor_delta_capacity_ah"])
    cont = fwd_summary.get("continuation")
    if isinstance(cont, Mapping):
        if cont.get("baseline_0p1c_discharge_capacity_ah") is not None:
            return float(cont["baseline_0p1c_discharge_capacity_ah"])
    return None


def _extract_track_a_ensemble_capacity_summary(track_a_dir: Path, track_a_ckpt_path: Path) -> dict[str, float | int] | None:
    particles_path = track_a_dir / "track_a_particles.json"
    if not particles_path.is_file() or not track_a_ckpt_path.is_file():
        return None
    particles = json.loads(particles_path.read_text(encoding="utf-8"))
    ckpt = json.loads(track_a_ckpt_path.read_text(encoding="utf-8"))
    weights = np.asarray(ckpt.get("sei_belief", {}).get("sei_weights", []), dtype=np.float64)
    caps: list[float] = []
    valid_w: list[float] = []
    for idx, rec in enumerate(particles):
        if rec.get("status") != "completed":
            continue
        cap = (rec.get("y_obs") or {}).get("end_discharge_capacity_ah")
        if cap is None or not math.isfinite(float(cap)):
            continue
        w = float(weights[idx]) if idx < weights.size else (1.0 / max(len(particles), 1))
        caps.append(float(cap))
        valid_w.append(max(w, 0.0))
    if not caps:
        return None
    cap_arr = np.asarray(caps, dtype=np.float64)
    w_arr = np.asarray(valid_w, dtype=np.float64)
    if float(np.sum(w_arr)) <= 0.0:
        w_arr = np.full_like(cap_arr, 1.0 / len(cap_arr))
    else:
        w_arr = w_arr / float(np.sum(w_arr))
    mean = float(np.sum(w_arr * cap_arr))
    var = float(np.sum(w_arr * np.square(cap_arr - mean)))
    order = np.argsort(cap_arr)
    s_vals = cap_arr[order]
    s_w = w_arr[order]
    mid_cdf = np.cumsum(s_w) - 0.5 * s_w
    return {
        "valid_particles": int(cap_arr.size),
        "weighted_mean_ah": mean,
        "weighted_std_ah": float(math.sqrt(max(var, 0.0))),
        "weighted_q05_ah": float(np.interp(0.05, mid_cdf, s_vals)),
        "weighted_q50_ah": float(np.interp(0.50, mid_cdf, s_vals)),
        "weighted_q95_ah": float(np.interp(0.95, mid_cdf, s_vals)),
        "unweighted_mean_ah": float(np.mean(cap_arr)),
    }


def _compute_post_gate_qv_metrics(
    *,
    fwd_dir: Path,
    end_observation_qv: np.ndarray,
    twin_end_cap_ah: float | None,
) -> dict[str, float | None]:
    real_cap_ah = float(end_observation_qv[-1, 0]) * 3.5
    twin_gap = (
        None
        if twin_end_cap_ah is None or not math.isfinite(float(twin_end_cap_ah))
        else float(twin_end_cap_ah) - real_cap_ah
    )
    twin_rel_pct = None if twin_gap is None else 100.0 * twin_gap / real_cap_ah

    voltage_rmse_v: float | None = None
    encoded_rmse: float | None = None
    rpt_path = fwd_dir / "terminal_nominal_rpt.json"
    if rpt_path.is_file():
        rpt_payload = json.loads(rpt_path.read_text(encoding="utf-8"))
        qv_raw = (rpt_payload.get("qv_summary") or {}).get("model_encoded_qv")
        if qv_raw is not None:
            model_qv = np.asarray(qv_raw, dtype=np.float64)
            obs_qv = np.asarray(end_observation_qv, dtype=np.float64)
            if model_qv.shape == (100, 2) and obs_qv.shape == (100, 2):
                voltage_rmse_v = float(np.sqrt(np.mean(np.square(1.7 * (model_qv[:, 1] - obs_qv[:, 1])))))
                encoded_rmse = float(np.sqrt(np.mean(np.square(model_qv - obs_qv))))
    return {
        "real_end_discharge_capacity_ah": real_cap_ah,
        "twin_end_discharge_capacity_ah": (None if twin_end_cap_ah is None else float(twin_end_cap_ah)),
        "twin_minus_real_ah": twin_gap,
        "twin_relative_error_pct": twin_rel_pct,
        "voltage_rmse_mv": None if voltage_rmse_v is None else 1000.0 * voltage_rmse_v,
        "encoded_qv_rmse": encoded_rmse,
    }


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.pending")
    tmp.write_text(
        json.dumps(_json_safe(dict(payload)), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _validate_rpt_sequence(rpt_cycles: Sequence[int]) -> tuple[int, ...]:
    cycles: list[int] = []
    for raw in rpt_cycles:
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"closed-loop RPT milestones must be integers, got {raw!r}")
        c = int(raw)
        if c < 0:
            raise ValueError(f"closed-loop RPT milestones must be >= 0, got {c!r}")
        cycles.append(c)
    if len(cycles) < 2:
        raise ValueError(f"rpt_cycles must contain at least 2 RPT milestones, got {tuple(cycles)!r}")
    for a, b in zip(cycles[:-1], cycles[1:]):
        if b <= a:
            raise ValueError(
                f"closed-loop requires strictly increasing RPT milestones, got ({a}, {b})"
            )
    return tuple(cycles)


def _expand_interval_actions_and_cycles(
    *,
    rpt_cycles: tuple[int, ...],
    action: Sequence[float] | None,
    action_schedule: Sequence[Sequence[Sequence[float]]] | None,
    cycles_per_interval: int | Sequence[int] | None,
) -> list[tuple[tuple[float, float, float, float], ...]]:
    from mscc_simulation.arbitrary_rpt_runner import expand_action_schedule

    n_intervals = len(rpt_cycles) - 1
    if action is not None and action_schedule is not None:
        raise ValueError("specify at most one of action or action_schedule")

    if isinstance(cycles_per_interval, (list, tuple)):
        if len(cycles_per_interval) != n_intervals:
            raise ValueError(
                f"cycles_per_interval sequence length {len(cycles_per_interval)} != {n_intervals}"
            )
        counts = [int(v) for v in cycles_per_interval]
    elif cycles_per_interval is None:
        counts = [int(b - a) for a, b in zip(rpt_cycles[:-1], rpt_cycles[1:])]
    else:
        counts = [int(cycles_per_interval)] * n_intervals

    schedules: list[tuple[tuple[float, float, float, float], ...]] = []
    if action_schedule is not None:
        if len(action_schedule) != n_intervals:
            raise ValueError(
                f"action_schedule must provide {n_intervals} per-interval schedules, "
                f"got {len(action_schedule)}"
            )
        for idx, sub in enumerate(action_schedule):
            schedules.append(expand_action_schedule(action_schedule=sub, cycles=counts[idx]))
    else:
        act = DEFAULT_ANCHOR_ACTION if action is None else tuple(float(v) for v in action)
        for idx in range(n_intervals):
            schedules.append(expand_action_schedule(action=act, cycles=counts[idx]))
    return schedules


def _validate_qv_array(observation_qv: Any, *, label: str) -> np.ndarray:
    arr = np.asarray(observation_qv, dtype=np.float32)
    if arr.shape != (100, 2) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must be finite with shape (100, 2), got {arr.shape}")
    return arr


def _default_native_context_loader(checkpoint_path: str | Path) -> Any:
    from mscc_simulation.endpoint_state import (
        NativeEndpointContext,
        load_endpoint_checkpoint,
    )

    ckpt = load_endpoint_checkpoint(checkpoint_path)
    return NativeEndpointContext.from_rpt_checkpoint(ckpt)


def _extract_cycle_records_and_rpt_info(
    interval_summary: Mapping[str, Any],
    *,
    interval_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_records = interval_summary.get("cycle_records")
    cont = interval_summary.get("continuation")
    cont_map: Mapping[str, Any] = cont if isinstance(cont, Mapping) else {}
    if isinstance(raw_records, Sequence) and not isinstance(raw_records, (str, bytes)):
        cycle_records = [dict(rec) for rec in raw_records]
    else:
        cycles_meta = interval_summary.get("cycles")
        if not isinstance(cycles_meta, Sequence) or isinstance(cycles_meta, (str, bytes)):
            cycles_meta = cont_map.get("cycles")
        if not isinstance(cycles_meta, Sequence) or isinstance(cycles_meta, (str, bytes)):
            cont_path = interval_dir / "continuation_summary.json"
            if cont_path.is_file():
                cont_disk = json.loads(cont_path.read_text(encoding="utf-8"))
                if isinstance(cont_disk, Mapping):
                    cont_map = cont_disk
                    cycles_meta = cont_disk.get("cycles")
        if not isinstance(cycles_meta, Sequence) or isinstance(cycles_meta, (str, bytes)):
            raise RuntimeError("interval forward summary missing cycle records")
        cycle_records = []
        for row in cycles_meta:
            if row.get("status") != "completed":
                raise RuntimeError(
                    f"interval cycle {row.get('cycle_number')} did not complete: {row.get('status')!r}"
                )
            rel_path = row.get("result_path")
            if isinstance(rel_path, str) and rel_path:
                full_file = interval_dir / rel_path
                if full_file.is_file():
                    payload = json.loads(full_file.read_text(encoding="utf-8"))
                    inner = payload.get("result")
                    cycle_records.append(dict(inner if isinstance(inner, Mapping) else payload))
                    continue
            cycle_records.append(dict(row))

    rpt_info = dict(
        interval_summary.get("terminal_nominal_rpt")
        or cont_map.get("terminal_nominal_rpt")
        or {}
    )
    rpt_json_path = interval_dir / "terminal_nominal_rpt.json"
    if rpt_json_path.is_file():
        disk_rpt = json.loads(rpt_json_path.read_text(encoding="utf-8"))
        for k, v in disk_rpt.items():
            rpt_info.setdefault(k, v)
    return cycle_records, rpt_info


def _derive_native_identity_physical_11d(
    context: Any,
    *,
    base_11d_info: Mapping[str, Any],
    prior_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Read continuous native `<eps_s>_V`, `<theta>_V` while keeping kinetic 11D fixed."""
    from identification_11d.sbi_0p1c_prior import decode_parameters
    from configs.cell_specs import lg_mj1_spec as mj1
    from identification_7d.fixed_parameters import (
        _ENDPOINT_PRIOR_TO_SHORT,
        _EXPECTED_11D_NAMES,
    )
    from mscc_simulation.endpoint_initial_state import extract_native_particle_fields

    params_cfg = list(prior_cfg["prior"]["parameters"])
    if "sampling_coordinates_11d" in base_11d_info and base_11d_info["sampling_coordinates_11d"] is not None:
        base_coords = np.asarray(base_11d_info["sampling_coordinates_11d"], dtype=np.float64)
        phys_arr = decode_parameters(base_coords, dict(prior_cfg))
        base_phys_cfg = {p["name"]: float(phys_arr[i]) for i, p in enumerate(params_cfg)}
    else:
        raw_phys = base_11d_info.get("physical_values")
        if isinstance(raw_phys, Mapping):
            base_phys_cfg = {}
            for p in params_cfg:
                cfg_name = p["name"]
                short_name = _ENDPOINT_PRIOR_TO_SHORT[cfg_name]
                if cfg_name in raw_phys:
                    base_phys_cfg[cfg_name] = float(raw_phys[cfg_name])
                elif short_name in raw_phys:
                    base_phys_cfg[cfg_name] = float(raw_phys[short_name])
                else:
                    raise KeyError(f"base_11d_info.physical_values missing {cfg_name!r} / {short_name!r}")
        elif isinstance(raw_phys, Sequence) and not isinstance(raw_phys, (str, bytes)) and len(raw_phys) == len(params_cfg):
            phys_by_short = {name: float(val) for name, val in zip(_EXPECTED_11D_NAMES, raw_phys, strict=True)}
            base_phys_cfg = {
                p["name"]: phys_by_short[_ENDPOINT_PRIOR_TO_SHORT[p["name"]]]
                for p in params_cfg
            }
        else:
            raise KeyError("base_11d_info requires 'sampling_coordinates_11d' or length-11 'physical_values'")

    base_phys_short = {
        _ENDPOINT_PRIOR_TO_SHORT[p["name"]]: float(base_phys_cfg[p["name"]])
        for p in params_cfg
    }
    base_coords_list = [
        math.log10(base_phys_cfg[p["name"]]) if bool(p["log10"]) else float(base_phys_cfg[p["name"]])
        for p in params_cfg
    ]

    sol = getattr(context, "native_solution", None)
    if sol is None:
        return {
            **dict(base_11d_info),
            "eleven_d_source": "native_plant_identity_continuation",
            "rpt_cycle": int(context.rpt_cycle),
            "source_phase": str(context.source_phase),
            "sampling_coordinates_11d": base_coords_list,
            "physical_values": base_phys_short,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "source_matched": False,
        }

    fields = extract_native_particle_fields(sol, target_model=sol.all_models[-1])
    xw_n = np.asarray(fields.negative_axial_weights, dtype=np.float64)
    xw_p = np.asarray(fields.positive_axial_weights, dtype=np.float64)
    rw_n = np.asarray(fields.negative_radial_weights, dtype=np.float64)
    rw_p = np.asarray(fields.positive_radial_weights, dtype=np.float64)
    xw_n = xw_n / float(np.sum(xw_n))
    xw_p = xw_p / float(np.sum(xw_p))
    rw_n = rw_n / float(np.sum(rw_n))
    rw_p = rw_p / float(np.sum(rw_p))

    eps_n_mean = float(np.dot(xw_n, fields.negative_eps_s))
    eps_p_mean = float(np.dot(xw_p, fields.positive_eps_s))

    base_params = mj1.get_base_params_mj1([1.0] * 11)
    c_max_n = float(base_params["Maximum concentration in negative electrode [mol.m-3]"])
    c_max_p = float(base_params["Maximum concentration in positive electrode [mol.m-3]"])
    theta_n_mean = float(
        np.dot(xw_n * fields.negative_eps_s, fields.negative_c_s_mol_m3 @ rw_n)
        / (eps_n_mean * c_max_n)
    )
    theta_p_mean = float(
        np.dot(xw_p * fields.positive_eps_s, fields.positive_c_s_mol_m3 @ rw_p)
        / (eps_p_mean * c_max_p)
    )

    updated_phys_cfg = dict(base_phys_cfg)
    updated_phys_cfg["eps_s_n"] = eps_n_mean
    updated_phys_cfg["eps_s_p"] = eps_p_mean
    updated_phys_cfg["theta_n_init"] = theta_n_mean
    updated_phys_cfg["theta_p_init"] = theta_p_mean

    updated_coords = [
        math.log10(updated_phys_cfg[p["name"]]) if bool(p["log10"]) else float(updated_phys_cfg[p["name"]])
        for p in params_cfg
    ]
    updated_phys_short = {
        _ENDPOINT_PRIOR_TO_SHORT[p["name"]]: float(updated_phys_cfg[p["name"]])
        for p in params_cfg
    }

    return {
        "eleven_d_source": "native_plant_identity_continuation",
        "rpt_cycle": int(context.rpt_cycle),
        "source_phase": str(context.source_phase),
        "sampling_coordinates_11d": updated_coords,
        "physical_values": updated_phys_short,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "source_matched": False,
    }


def _sanitized_p2d_state_from_rpt(
    rpt_info: Mapping[str, Any],
    *,
    fallback_nominal_cap_ah: float = 3.5,
) -> dict[str, float]:
    """Extract only observable SOH/R telemetry, stripping internal or oracle state."""
    out: dict[str, float] = {}
    dis_cap = rpt_info.get("discharge_capacity_ah")
    if dis_cap is not None and math.isfinite(float(dis_cap)):
        out["soh"] = float(100.0 * float(dis_cap) / float(fallback_nominal_cap_ah))
    pulses = rpt_info.get("pulse_diagnostics")
    if isinstance(pulses, Mapping):
        for key in ("resistance_ohm", "r_ohm", "pulse_resistance_ohm"):
            if key in pulses and pulses[key] is not None and math.isfinite(float(pulses[key])):
                out["resistance_ohm"] = float(pulses[key])
                break
    elif isinstance(pulses, Sequence) and not isinstance(pulses, (str, bytes)):
        r_vals: list[float] = []
        for row in pulses:
            if not isinstance(row, Mapping):
                continue
            if row.get("model_dcir_candidate_available") is False:
                continue
            for key in ("resistance_ohm", "r_ohm", "pulse_resistance_ohm"):
                if key in row and row[key] is not None and math.isfinite(float(row[key])):
                    r_vals.append(float(row[key]))
                    break
        if r_vals:
            out["resistance_ohm"] = float(np.mean(r_vals))
    return out


def generate_p2d_anchor_trajectory(
    *,
    cell_id: int,
    rpt_cycles: Sequence[int] = (200, 300, 400),
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[Sequence[float]]] | None = None,
    cycles_per_interval: int | Sequence[int] | None = None,
    initial_checkpoint_path: str | Path | None = None,
    anchor_11d_info: Mapping[str, Any] | None = None,
    anchor_11d_by_rpt: Mapping[int, Mapping[str, Any]] | None = None,
    anchor_7d_info: Mapping[str, Any],
    output_dir: str | Path,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    prior_config_path: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    interval_runner: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate an isolated real_p2d_anchor observation sequence across RPT intervals.

    Oracle parameters used by the anchor plant are NEVER exported into
    ``interval_observations`` or ``anchor_trajectory_sanitized.json``; only
    terminal-measurable MSCC observables and post-RPT 0.1C ``(100, 2)`` Q-V
    observations are passed across the plant/twin boundary.
    """
    from identification_7d.mscc_precheck import extract_mscc_external_observables
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from mscc_simulation.arbitrary_rpt_runner import (
        resolve_endpoint_checkpoint_path,
        run_adjacent_rpt_mscc,
    )

    cycles = _validate_rpt_sequence(rpt_cycles)
    schedules = _expand_interval_actions_and_cycles(
        rpt_cycles=cycles,
        action=action,
        action_schedule=action_schedule,
        cycles_per_interval=cycles_per_interval,
    )
    if anchor_11d_info is None and anchor_11d_by_rpt is None:
        raise ValueError("generate_p2d_anchor_trajectory requires explicit anchor_11d_info or anchor_11d_by_rpt")
    if not isinstance(anchor_7d_info, Mapping) or "seven_d_log10" not in anchor_7d_info:
        raise ValueError("generate_p2d_anchor_trajectory requires explicit anchor_7d_info with seven_d_log10")

    root = Path(project_root or PROJECT_ROOT).resolve()
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    results_path = Path(results_dir or results_root()).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    resolved_11d_prior = (
        Path(eleven_d_prior_config_path).expanduser().resolve()
        if eleven_d_prior_config_path is not None
        else (root / "configs/sbi_0p1c_prior.json").resolve()
    )
    prior_cfg = load_prior_config(resolved_11d_prior)

    current_ckpt = resolve_endpoint_checkpoint_path(
        results_dir=results_path,
        cell_id=int(cell_id),
        start_rpt_cycle=int(cycles[0]),
        checkpoint_path=initial_checkpoint_path,
        allow_missing=(initial_checkpoint_path is None and int(cycles[0]) == 0),
    )
    runner = interval_runner or run_adjacent_rpt_mscc

    from identification_7d.mscc_track_a import DEFAULT_TRACK_A_SEI_OBSERVABLES

    interval_observations: dict[tuple[int, int], dict[str, Any]] = {}
    sanitized_intervals_disk: dict[str, Any] = {}
    start_cap_ah = 3.5
    current_anchor_qv: np.ndarray | None = None
    anchor_active_observables = [
        name for name in DEFAULT_TRACK_A_SEI_OBSERVABLES if name != "end_charge_capacity_ah"
    ]

    for idx, (start_rpt, end_rpt) in enumerate(zip(cycles[:-1], cycles[1:])):
        if anchor_11d_by_rpt is not None and int(start_rpt) in anchor_11d_by_rpt:
            step_11d = dict(anchor_11d_by_rpt[int(start_rpt)])
        elif idx == 0 and anchor_11d_info is not None:
            step_11d = dict(anchor_11d_info)
        else:
            # Maintain physical continuity of anchor active material and Li inventory from its own checkpoint.
            ctx = _default_native_context_loader(current_ckpt)
            base_ref = dict(anchor_11d_info or next(iter((anchor_11d_by_rpt or {}).values())))
            step_11d = _derive_native_identity_physical_11d(ctx, base_11d_info=base_ref, prior_cfg=prior_cfg)

        step_7d = {
            **dict(anchor_7d_info),
            "seven_d_source": str(anchor_7d_info.get("seven_d_source", "p2d_anchor")),
            "seven_d_source_kind": str(anchor_7d_info.get("seven_d_source_kind", "explicit_anchor_7d")),
            "seven_d_role": str(anchor_7d_info.get("seven_d_role", "feasibility_seed")),
            "seven_d_mode": str(anchor_7d_info.get("seven_d_mode", "explicit_vector")),
            "num_samples": int(anchor_7d_info.get("num_samples", 1)),
            "seed": int(anchor_7d_info.get("seed", 0)),
        }
        interval_dir = out_path / f"interval_{start_rpt}_{end_rpt}"
        raw_summary = runner(
            cell_id=int(cell_id),
            start_rpt_cycle=int(start_rpt),
            end_rpt_cycle=int(end_rpt),
            action_schedule=[list(a) for a in schedules[idx]],
            checkpoint_path=current_ckpt,
            eleven_d_source="conditional_sbi",
            eleven_d_info=step_11d,
            start_observation_qv=current_anchor_qv,
            seven_d_source="track_a",
            seven_d_inferer=lambda *_a, _d=step_7d, **_k: dict(_d),
            export_terminal_rpt_checkpoint=True,
            output_dir=interval_dir,
            data_dir=data_path,
            results_dir=results_path,
            project_root=root,
            simulation_config_path=simulation_config_path,
            prior_config_path=resolved_11d_prior,
            track_a_prior_path=prior_config_path,
        )
        cycle_records, rpt_info = _extract_cycle_records_and_rpt_info(
            raw_summary, interval_dir=interval_dir
        )
        full_complete = bool(rpt_info.get("full_rpt_protocol_complete") is True)
        exported_ok = bool(rpt_info.get("checkpoint_exported") is True)
        exported_ckpt = rpt_info.get("checkpoint_path")
        if not full_complete or not exported_ok or not exported_ckpt:
            raise ClosedLoopRPTGateError(
                f"anchor interval RPT{start_rpt}->RPT{end_rpt} failed nominal RPT export: "
                f"status={rpt_info.get('status')!r}, full_rpt_protocol_complete={full_complete}"
            )
        qv_raw = (rpt_info.get("qv_summary") or {}).get("model_encoded_qv")
        end_qv = _validate_qv_array(qv_raw, label=f"anchor RPT{end_rpt} end_observation_qv")

        if idx == 0:
            if raw_summary.get("baseline_0p1c_discharge_capacity_ah") is not None:
                start_cap_ah = float(raw_summary["baseline_0p1c_discharge_capacity_ah"])
            elif isinstance(raw_summary.get("continuation"), Mapping) and raw_summary["continuation"].get("baseline_0p1c_discharge_capacity_ah") is not None:
                start_cap_ah = float(raw_summary["continuation"]["baseline_0p1c_discharge_capacity_ah"])
            elif raw_summary.get("anchor_discharge_capacity_ah") is not None:
                start_cap_ah = float(raw_summary["anchor_discharge_capacity_ah"])
        # Record start capacity before updating for the next interval; extract only external observables.
        observables = extract_mscc_external_observables(
            cycle_records=cycle_records,
            end_0p1c_diagnostic=rpt_info,
            start_capacity_ah=start_cap_ah,
        )
        end_cap = rpt_info.get("discharge_capacity_ah")
        next_start_cap = float(end_cap) if end_cap is not None else start_cap_ah
        p2d_state = _sanitized_p2d_state_from_rpt(rpt_info)
        obs_entry = {
            "observation_source": "real_p2d_anchor",
            "full_rpt_protocol_complete": True,
            "start_capacity_ah": float(start_cap_ah),
            "end_discharge_capacity_ah": float(next_start_cap),
            "end_observation_qv": end_qv,
            "end_qv_mask": True,
            "active_observables": list(anchor_active_observables),
            "observables": observables,
            "observed_p2d_state": p2d_state,
            "observed_p2d_std": {"soh": 0.25, "resistance_ohm": 0.001},
        }
        interval_observations[(int(start_rpt), int(end_rpt))] = obs_entry
        sanitized_intervals_disk[f"{start_rpt}->{end_rpt}"] = {
            "observation_source": "real_p2d_anchor",
            "full_rpt_protocol_complete": True,
            "start_capacity_ah": float(start_cap_ah),
            "end_discharge_capacity_ah": float(next_start_cap),
            "end_qv_mask": True,
            "active_observables": list(anchor_active_observables),
            "observables": observables,
            "observed_p2d_state": p2d_state,
            "end_observation_qv": end_qv.tolist(),
        }
        start_cap_ah = next_start_cap
        current_anchor_qv = end_qv
        current_ckpt = Path(str(exported_ckpt)).expanduser().resolve()

    sanitized_path = out_path / "anchor_trajectory_sanitized.json"
    _write_json_atomic(
        sanitized_path,
        {
            "cell_id": int(cell_id),
            "rpt_cycles": list(cycles),
            "observation_source": "real_p2d_anchor",
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "intervals": sanitized_intervals_disk,
        },
    )
    return {
        "status": "completed",
        "cell_id": int(cell_id),
        "rpt_cycles": list(cycles),
        "interval_observations": interval_observations,
        "sanitized_manifest_path": str(sanitized_path),
    }


def _enforce_rpt_update_gate(
    interval_obs: Mapping[str, Any] | None,
    *,
    twin_rpt_info: Mapping[str, Any],
    interval_label: str,
) -> dict[str, Any]:
    """Validate that both target observation and Twin RPT satisfy RPT update criteria."""
    if not isinstance(interval_obs, Mapping):
        raise ClosedLoopRPTGateError(f"{interval_label}: missing target observation payload")
    obs_source = interval_obs.get("observation_source")
    try:
        validated_source = _validate_real_observation_source(
            obs_source, caller="run_mscc_closed_loop_rolling"
        )
    except ValueError as exc:
        raise ClosedLoopRPTGateError(f"{interval_label}: invalid observation_source: {exc}") from exc

    if interval_obs.get("full_rpt_protocol_complete") is not True:
        raise ClosedLoopRPTGateError(
            f"{interval_label}: target full_rpt_protocol_complete must be True before dual updates"
        )

    if twin_rpt_info.get("full_rpt_protocol_complete") is not True:
        raise ClosedLoopRPTGateError(
            f"{interval_label}: twin nominal RPT incomplete "
            f"(full_rpt_protocol_complete={twin_rpt_info.get('full_rpt_protocol_complete')!r})"
        )
    if twin_rpt_info.get("checkpoint_exported") is not True or not twin_rpt_info.get("checkpoint_path"):
        raise ClosedLoopRPTGateError(
            f"{interval_label}: twin failed to export full_charge native checkpoint"
        )
    twin_ckpt_path = Path(str(twin_rpt_info["checkpoint_path"])).expanduser().resolve()
    if not twin_ckpt_path.is_file():
        raise ClosedLoopRPTGateError(
            f"{interval_label}: exported twin checkpoint not found on disk: {twin_ckpt_path}"
        )

    end_qv = _validate_qv_array(
        interval_obs.get("end_observation_qv"),
        label=f"{interval_label} end_observation_qv",
    )
    return {
        "observation_source": validated_source,
        "twin_checkpoint_path": twin_ckpt_path,
        "end_observation_qv": end_qv,
        "observables": dict(interval_obs["observables"]),
        "active_observables": interval_obs.get("active_observables"),
        "obs_noise_scales": interval_obs.get("obs_noise_scales"),
        "observed_5d": interval_obs.get("observed_5d"),
        "observed_5d_mask": interval_obs.get("observed_5d_mask"),
        "observed_pulse_r": interval_obs.get("observed_pulse_r"),
        "observed_p2d_state": interval_obs.get("observed_p2d_state"),
        "observed_p2d_std": interval_obs.get("observed_p2d_std"),
        "end_qv": end_qv,
        "end_qv_mask": bool(interval_obs.get("end_qv_mask", False)),
    }


def _track_a_particle_worker(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    from identification_7d.mscc_track_a import run_track_a_particle

    return run_track_a_particle(**dict(kwargs))


def _execute_track_a_ensemble_particles(
    *,
    track_a_dir: Path,
    n_particles: int,
    parallel_workers: int,
    particle_runner: Callable[..., dict[str, Any]] | None,
    data_dir: Path,
    results_dir: Path,
    simulation_config_path: Path,
    eleven_d_prior_config_path: Path,
) -> list[dict[str, Any]]:
    from identification_7d.mscc_track_a import run_track_a_particle

    tasks = [
        {
            "output_dir": str(track_a_dir),
            "particle_index": int(idx),
            "data_dir": str(data_dir),
            "results_dir": str(results_dir),
            "simulation_config_path": str(simulation_config_path),
            "eleven_d_prior_config_path": str(eleven_d_prior_config_path),
        }
        for idx in range(int(n_particles))
    ]
    if particle_runner is None and int(parallel_workers) > 1:
        max_w = min(int(parallel_workers), int(n_particles))
        with ProcessPoolExecutor(max_workers=max_w) as pool:
            return list(pool.map(_track_a_particle_worker, tasks))
    runner = particle_runner or run_track_a_particle
    return [runner(**task) for task in tasks]


def _resolve_initial_start_qv(
    *,
    cell_id: int,
    first_rpt: int,
    observation_qv_source: str,
    start_observation_qv: Any | None,
    p2d_anchor_manifest: Mapping[str, Any] | None,
    data_dir: Path,
) -> tuple[np.ndarray, str]:
    from mscc_simulation.arbitrary_rpt_runner import load_observation_qv

    if start_observation_qv is not None:
        return (
            _validate_qv_array(start_observation_qv, label="start_observation_qv"),
            "explicit_start_observation_qv",
        )
    if p2d_anchor_manifest is not None and p2d_anchor_manifest.get("initial_observation_qv") is not None:
        return (
            _validate_qv_array(
                p2d_anchor_manifest["initial_observation_qv"],
                label="p2d_anchor_manifest.initial_observation_qv",
            ),
            "p2d_anchor_initial_observation_qv",
        )
    if observation_qv_source == "hardware_0p1c":
        if int(first_rpt) == 0:
            raise ValueError(
                "LG MJ1 lacks fresh (RPT0) 0.1C Q-V curves; pass explicit start_observation_qv "
                "or start from RPT100/200/300/400."
            )
        return (
            load_observation_qv(data_dir, cell_id=int(cell_id), rpt_cycle=int(first_rpt)),
            f"lg_mj1_recorded_rpt{first_rpt}_qv",
        )
    if observation_qv_source == "p2d_anchor_nominal_rpt":
        if int(first_rpt) != 200:
            raise ValueError(
                f"p2d_anchor_nominal_rpt requires explicit start_observation_qv when starting "
                f"at RPT{first_rpt} != 200 to avoid mixing nominal MJ1 Q-V with MSCC aging"
            )
        return (
            load_observation_qv(data_dir, cell_id=int(cell_id), rpt_cycle=200),
            "lg_mj1_recorded_rpt200_bootstrap_qv",
        )
    raise ValueError(
        "observation_qv_source='explicit' requires explicit start_observation_qv"
    )


def run_mscc_closed_loop_rolling(
    *,
    cell_id: int,
    rpt_cycles: Sequence[int] = (200, 300, 400),
    action: Sequence[float] | None = None,
    action_schedule: Sequence[Sequence[Sequence[float]]] | None = None,
    cycles_per_interval: int | Sequence[int] | None = None,
    initial_checkpoint_path: str | Path | None = None,
    initial_checkpoint_mode: str = "auto",
    terminal_unsupported_11d_policy: str = "strict",
    eleven_d_model_dir: str | Path | None = None,
    eleven_d_prior_config_path: str | Path | None = None,
    eleven_d_mode: str = "draw",
    eleven_d_draw_count: int = 5,
    eleven_d_draw_index: int = 0,
    eleven_d_seed: int = 1106,
    eleven_d_device: str = "cpu",
    seven_d_mode: str = "posterior_mean",
    weak_eval_policy: str = "fixed_prior_mode",
    prior_config_path: str | Path | None = None,
    simulation_config_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    project_root: str | Path | None = None,
    n_particles: int = 16,
    seed: int = 2026,
    parallel_workers: int = 1,
    observation_qv_source: str = "p2d_anchor_nominal_rpt",
    start_observation_qv: Any | None = None,
    target_interval_observations: Mapping[tuple[int, int], Mapping[str, Any]] | None = None,
    p2d_anchor_manifest: Mapping[str, Any] | None = None,
    anchor_11d_info: Mapping[str, Any] | None = None,
    anchor_11d_by_rpt: Mapping[int, Mapping[str, Any]] | None = None,
    anchor_7d_info: Mapping[str, Any] | None = None,
    init_twin_soh: float | None = None,
    mdh_protocol_rewrites: Sequence[Mapping[str, Any]] | None = None,
    dry_run: bool = False,
    context_loader: Callable[[str | Path], Any] | None = None,
    eleven_d_inferrer: Callable[..., Mapping[str, Any]] | None = None,
    interval_forward_runner: Callable[..., Mapping[str, Any]] | None = None,
    track_a_preparer: Callable[..., Mapping[str, Any]] | None = None,
    track_a_particle_runner: Callable[..., dict[str, Any]] | None = None,
    track_a_aggregator: Callable[..., Mapping[str, Any]] | None = None,
    p2d_anchor_generator: Callable[..., Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Issue #29 RPT-gated multi-interval closed-loop inference & continuation."""
    from identification_11d.endpoint_shared import infer_endpoint_conditional_11d
    from identification_7d.mscc_track_a import (
        TrackAClosedLoopCoordinator,
        aggregate_track_a_update,
        infer_adjacent_rpt_track_a_seven_d,
        prepare_track_a_ensemble,
    )
    from mscc_simulation.arbitrary_rpt_runner import (
        DEFAULT_QUERY_RESULTS_RELATIVE,
        DEFAULT_SIMULATION_CONFIG,
        _load_protocol_metadata_without_mdh_feature,
        resolve_endpoint_checkpoint_path,
        run_adjacent_rpt_mscc,
    )
    from identification_7d.prior import DEFAULT_PRIOR_PATH as DEFAULT_SEVEN_D_PRIOR_PATH

    if observation_qv_source not in VALID_OBSERVATION_QV_SOURCES:
        raise ValueError(
            f"observation_qv_source must be in {VALID_OBSERVATION_QV_SOURCES}, "
            f"got {observation_qv_source!r}"
        )
    if initial_checkpoint_mode not in VALID_INITIAL_CHECKPOINT_MODES:
        raise ValueError(
            f"initial_checkpoint_mode must be in {VALID_INITIAL_CHECKPOINT_MODES}, "
            f"got {initial_checkpoint_mode!r}"
        )
    if terminal_unsupported_11d_policy not in VALID_TERMINAL_UNSUPPORTED_11D_POLICIES:
        raise ValueError(
            f"terminal_unsupported_11d_policy must be in {VALID_TERMINAL_UNSUPPORTED_11D_POLICIES}, "
            f"got {terminal_unsupported_11d_policy!r}"
        )
    if initial_checkpoint_mode == "cold_qv" and initial_checkpoint_path is not None:
        raise ValueError("initial_checkpoint_path cannot be passed with initial_checkpoint_mode='cold_qv'")

    cid = int(cell_id)
    cycles = _validate_rpt_sequence(rpt_cycles)
    pairs = list(zip(cycles[:-1], cycles[1:]))
    schedules = _expand_interval_actions_and_cycles(
        rpt_cycles=cycles,
        action=action,
        action_schedule=action_schedule,
        cycles_per_interval=cycles_per_interval,
    )

    root = Path(project_root or PROJECT_ROOT).resolve()
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    results_path = Path(results_dir or results_root()).expanduser().resolve()
    resolved_11d_model = (
        Path(eleven_d_model_dir).expanduser().resolve()
        if eleven_d_model_dir is not None
        else (root / DEFAULT_CONDITIONAL_11D_MODEL_RELATIVE).resolve()
    )
    resolved_11d_prior = (
        Path(eleven_d_prior_config_path).expanduser().resolve()
        if eleven_d_prior_config_path is not None
        else (root / "configs/sbi_0p1c_prior.json").resolve()
    )
    resolved_7d_prior = (
        Path(prior_config_path).expanduser().resolve()
        if prior_config_path is not None
        else Path(DEFAULT_SEVEN_D_PRIOR_PATH).resolve()
    )
    resolved_sim_cfg = (
        Path(simulation_config_path).expanduser().resolve()
        if simulation_config_path is not None
        else (root / DEFAULT_SIMULATION_CONFIG).resolve()
    )
    if initial_checkpoint_mode == "cold_qv":
        resolved_init_ckpt = None
    else:
        allow_missing_ckpt = initial_checkpoint_mode == "auto" and (
            initial_checkpoint_path is None
            and (
                observation_qv_source == "hardware_0p1c"
                or start_observation_qv is not None
                or int(cycles[0]) == 0
            )
        )
        resolved_init_ckpt = resolve_endpoint_checkpoint_path(
            results_dir=results_path,
            cell_id=cid,
            start_rpt_cycle=int(cycles[0]),
            checkpoint_path=initial_checkpoint_path,
            allow_missing=allow_missing_ckpt,
        )

    # Validate observation source requirements before creating output directories or running solvers.
    if observation_qv_source == "hardware_0p1c":
        missing = [p for p in pairs if target_interval_observations is None or p not in target_interval_observations]
        if missing:
            raise ValueError(
                f"hardware_0p1c requires explicit real hardware MSCC observations in "
                f"target_interval_observations for all intervals; missing={missing}. "
                "Will not fabricate hardware MSCC telemetry."
            )
    elif observation_qv_source == "explicit":
        missing = [p for p in pairs if target_interval_observations is None or p not in target_interval_observations]
        if missing or start_observation_qv is None:
            raise ValueError(
                "observation_qv_source='explicit' requires both start_observation_qv and "
                "target_interval_observations for every RPT interval."
            )

    if dry_run:
        return {
            "dry_run": True,
            "status": "dry_run_ready",
            "cell_id": cid,
            "rpt_cycles": list(cycles),
            "interval_pairs": [list(p) for p in pairs],
            "cycles_per_interval": [len(s) for s in schedules],
            "initial_checkpoint_mode": initial_checkpoint_mode,
            "initial_initialization_mode": ("cold_qv" if resolved_init_ckpt is None else "native_checkpoint"),
            "initial_checkpoint_path": (None if resolved_init_ckpt is None else str(resolved_init_ckpt)),
            "eleven_d_model_dir": str(resolved_11d_model),
            "terminal_unsupported_11d_policy": terminal_unsupported_11d_policy,
            "observation_qv_source": observation_qv_source,
            "mdh_protocol_rewrites": (None if mdh_protocol_rewrites is None else list(mdh_protocol_rewrites)),
            "n_particles": int(n_particles),
            "parallel_workers": int(parallel_workers),
            "noise_calibrated_from_hardware": False,
            "noise_scales_version": "uncalibrated_fisher_ruler_fallback",
            "track_b_status": "frozen",
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "source_matched": False,
        }

    if output_dir is None:
        raise ValueError("output_dir is required unless dry_run=True")
    out_path = Path(output_dir).expanduser().resolve()
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite existing closed-loop output_dir: {out_path}")
    out_path.mkdir(parents=True, exist_ok=True)
    summary_path = out_path / "closed_loop_summary.json"

    ctx_loader = context_loader or _default_native_context_loader
    infer_11d = eleven_d_inferrer or infer_endpoint_conditional_11d
    fwd_runner = interval_forward_runner or run_adjacent_rpt_mscc
    prep_fn = track_a_preparer or prepare_track_a_ensemble
    agg_fn = track_a_aggregator or aggregate_track_a_update
    anchor_gen = p2d_anchor_generator or generate_p2d_anchor_trajectory

    anchor_manifest = p2d_anchor_manifest
    interval_obs_map: dict[tuple[int, int], Mapping[str, Any]] = {}
    if target_interval_observations is not None:
        interval_obs_map = {tuple(map(int, k)): v for k, v in target_interval_observations.items()}  # type: ignore[misc]
    elif anchor_manifest is not None:
        interval_obs_map = {
            tuple(map(int, k)): v
            for k, v in dict(anchor_manifest["interval_observations"]).items()  # type: ignore[misc]
        }
    elif observation_qv_source == "p2d_anchor_nominal_rpt":
        if anchor_7d_info is None:
            raise ValueError(
                "p2d_anchor_nominal_rpt auto-generation requires explicit anchor_7d_info "
                "or precomputed target_interval_observations / p2d_anchor_manifest."
            )
        # If anchor_11d_info wasn't provided separately, infer anchor seed from initial context once (separated from twin).
        anchor_11d_seed_info = anchor_11d_info
        if anchor_11d_seed_info is None and anchor_11d_by_rpt is None:
            init_ctx = ctx_loader(resolved_init_ckpt)
            init_qv_anchor, _ = _resolve_initial_start_qv(
                cell_id=cid,
                first_rpt=int(cycles[0]),
                observation_qv_source=observation_qv_source,
                start_observation_qv=start_observation_qv,
                p2d_anchor_manifest=None,
                data_dir=data_path,
            )
            anchor_11d_seed_info = infer_11d(
                context=init_ctx,
                observation_qv=init_qv_anchor,
                model_dir=resolved_11d_model,
                prior_config_path=resolved_11d_prior,
                mode=eleven_d_mode,
                draw_count=eleven_d_draw_count,
                draw_index=eleven_d_draw_index,
                seed=eleven_d_seed + 97,
                device=eleven_d_device,
            )
        anchor_manifest = anchor_gen(
            cell_id=cid,
            rpt_cycles=cycles,
            action_schedule=[[list(a) for a in sched] for sched in schedules],
            cycles_per_interval=[len(s) for s in schedules],
            initial_checkpoint_path=resolved_init_ckpt,
            anchor_11d_info=anchor_11d_seed_info,
            anchor_11d_by_rpt=anchor_11d_by_rpt,
            anchor_7d_info=anchor_7d_info,
            output_dir=out_path / "p2d_anchor",
            data_dir=data_path,
            results_dir=results_path,
            project_root=root,
            simulation_config_path=resolved_sim_cfg,
            prior_config_path=resolved_7d_prior,
            eleven_d_prior_config_path=resolved_11d_prior,
        )
        interval_obs_map = {
            tuple(map(int, k)): v
            for k, v in dict(anchor_manifest["interval_observations"]).items()  # type: ignore[misc]
        }

    current_qv, start_qv_origin = _resolve_initial_start_qv(
        cell_id=cid,
        first_rpt=int(cycles[0]),
        observation_qv_source=observation_qv_source,
        start_observation_qv=start_observation_qv,
        p2d_anchor_manifest=anchor_manifest,
        data_dir=data_path,
    )
    from identification_11d.endpoint_shared import infer_snapshot_11d_from_qv

    current_twin_ckpt = resolved_init_ckpt
    if current_twin_ckpt is not None:
        current_context = ctx_loader(current_twin_ckpt)
        infer_kwargs = dict(
            context=current_context,
            observation_qv=current_qv,
            model_dir=resolved_11d_model,
            prior_config_path=resolved_11d_prior,
            mode=eleven_d_mode,
            draw_count=eleven_d_draw_count,
            draw_index=eleven_d_draw_index,
            seed=eleven_d_seed,
            device=eleven_d_device,
        )
        if eleven_d_inferrer is None:
            infer_kwargs["allow_any_full_charge_cycle"] = True
        current_11d = dict(infer_11d(**infer_kwargs))
    else:
        current_context = None
        current_11d = dict(
            infer_snapshot_11d_from_qv(
                observation_qv=current_qv,
                prior_config_path=resolved_11d_prior,
                mode=eleven_d_mode,
                draw_count=eleven_d_draw_count,
                draw_index=eleven_d_draw_index,
                seed=eleven_d_seed,
                device=eleven_d_device,
            )
        )
    initial_11d = dict(current_11d)
    initial_start_capacity_ah = float(current_qv[-1, 0]) * 3.5
    current_track_a_ckpt: Path | None = None
    completed_intervals: list[dict[str, Any]] = []

    def _base_summary(status: str, **extra: Any) -> dict[str, Any]:
        return {
            "status": status,
            "cell_id": cid,
            "rpt_cycles": list(cycles),
            "initial_checkpoint_mode": initial_checkpoint_mode,
            "initial_initialization_mode": ("cold_qv" if resolved_init_ckpt is None else "native_checkpoint"),
            "initial_checkpoint_path": (None if resolved_init_ckpt is None else str(resolved_init_ckpt)),
            "eleven_d_model_dir": str(resolved_11d_model),
            "terminal_unsupported_11d_policy": terminal_unsupported_11d_policy,
            "observation_qv_source": observation_qv_source,
            "start_qv_origin": start_qv_origin,
            "start_capacity_ah": initial_start_capacity_ah,
            "mdh_protocol_rewrites": (None if mdh_protocol_rewrites is None else list(mdh_protocol_rewrites)),
            "initial_eleven_d": initial_11d,
            "intervals": completed_intervals,
            "noise_calibrated_from_hardware": False,
            "noise_scales_version": "uncalibrated_fisher_ruler_fallback",
            "track_b_status": "frozen",
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "scientific_acceptance": False,
            "source_matched": False,
            **extra,
        }

    for idx, (start_rpt, end_rpt) in enumerate(pairs):
        interval_label = f"RPT{start_rpt}->RPT{end_rpt}"
        interval_root = out_path / f"twin/interval_{start_rpt}_{end_rpt}"
        fwd_dir = interval_root / "nominal_forward"
        track_a_dir = interval_root / "track_a"
        interval_init_mode = "cold_qv" if current_twin_ckpt is None else "native_checkpoint"
        interval_11d_source = "snapshot_0p1c" if current_twin_ckpt is None else "conditional_sbi"
        interval_11d_model_dir = None if current_twin_ckpt is None else resolved_11d_model

        # 1. Obtain current 7D vector (from prior at k=0, or Track A checkpoint at k>=1).
        seven_d_info = infer_adjacent_rpt_track_a_seven_d(
            track_a_checkpoint_path=current_track_a_ckpt,
            prior_config_path=resolved_7d_prior,
            seven_d_mode=seven_d_mode,
            weak_eval_policy=weak_eval_policy,
            n_particles=int(n_particles),
            seed=int(seed) + idx,
        )

        # 2. Protocol metadata without M/D/H features.
        proto_meta = _load_protocol_metadata_without_mdh_feature(
            root=root,
            cell_id=cid,
            start_rpt_cycle=int(start_rpt),
            end_rpt_cycle=int(end_rpt),
            data_dir=data_path,
            results_dir=results_path,
            query_dir=(results_path / DEFAULT_QUERY_RESULTS_RELATIVE).resolve(),
            interval_index_path=None,
        )

        # 3. Twin nominal MSCC forward + terminal two-mode nominal RPT checkpoint export.
        fwd_summary = fwd_runner(
            cell_id=cid,
            start_rpt_cycle=int(start_rpt),
            end_rpt_cycle=int(end_rpt),
            cycles=len(schedules[idx]),
            action_schedule=[list(a) for a in schedules[idx]],
            checkpoint_path=current_twin_ckpt,
            initialization_mode=interval_init_mode,
            eleven_d_source=interval_11d_source,
            eleven_d_model_dir=interval_11d_model_dir,
            eleven_d_mode=eleven_d_mode,
            eleven_d_draw_count=eleven_d_draw_count,
            eleven_d_draw_index=eleven_d_draw_index,
            eleven_d_seed=eleven_d_seed + idx,
            eleven_d_info=current_11d,
            start_observation_qv=current_qv,
            seven_d_source="track_a",
            seven_d_inferer=lambda *_a, _d=seven_d_info, **_k: dict(_d),
            track_a_checkpoint_path=current_track_a_ckpt,
            export_terminal_rpt_checkpoint=True,
            output_dir=fwd_dir,
            data_dir=data_path,
            results_dir=results_path,
            project_root=root,
            simulation_config_path=resolved_sim_cfg,
            prior_config_path=resolved_11d_prior,
            track_a_prior_path=resolved_7d_prior,
        )
        twin_cycle_records, twin_rpt_info = _extract_cycle_records_and_rpt_info(
            fwd_summary, interval_dir=fwd_dir
        )

        # 4. Surrogate-only inter-RPT Twin propagation (when checkpoint already exists).
        resume_for_prep: Path | None = current_track_a_ckpt
        if current_track_a_ckpt is not None and Path(current_track_a_ckpt).is_file():
            coord = TrackAClosedLoopCoordinator.load_checkpoint(current_track_a_ckpt)
            if coord.twin_estimator is not None and coord.twin_belief is not None:
                for cyc_rec in twin_cycle_records:
                    obs_map = cyc_rec.get("observation") if isinstance(cyc_rec.get("observation"), Mapping) else {}
                    merged_rec = {**obs_map, **cyc_rec}
                    prop_state = {
                        k: float(merged_rec[k])
                        for k in coord.twin_estimator.state_feature_names
                        if k in merged_rec and merged_rec[k] is not None
                    }
                    if prop_state:
                        coord.propagate_surrogate_cycle({**coord.twin_belief.mean, **prop_state})
            pre_agg_ckpt = interval_root / "track_a_pre_agg_checkpoint.json"
            coord.save_checkpoint(pre_agg_ckpt)
            resume_for_prep = pre_agg_ckpt

        # 5. Prepare + run Track A particle ensemble conditioned on Twin's native checkpoint (or Mode B cold start) & 11D.
        inferred_init_soh = (
            float(init_twin_soh)
            if init_twin_soh is not None
            else (
                100.0 * float(proto_meta["start_observation_capacity_ah"]) / 3.5
                if proto_meta.get("start_observation_capacity_ah") is not None
                else 100.0 * float(current_qv[-1, 0])
            )
        )
        prep_fn(
            output_dir=track_a_dir,
            cell_id=cid,
            start_rpt_cycle=int(start_rpt),
            end_rpt_cycle=int(end_rpt),
            action_schedule=[list(a) for a in schedules[idx]],
            n_particles=int(n_particles),
            seed=int(seed) + idx,
            weak_eval_policy=weak_eval_policy,
            checkpoint_path=current_twin_ckpt,
            resume_checkpoint_path=resume_for_prep,
            prior_config_path=resolved_7d_prior,
            init_twin=(resume_for_prep is None),
            twin_init_soh=inferred_init_soh if resume_for_prep is None else None,
            eleven_d_source=interval_11d_source,
            eleven_d_model_dir=interval_11d_model_dir,
            eleven_d_info=current_11d,
            start_observation_qv=current_qv,
            protocol_history=proto_meta["protocol_history"],
        )
        _execute_track_a_ensemble_particles(
            track_a_dir=track_a_dir,
            n_particles=int(n_particles),
            parallel_workers=int(parallel_workers),
            particle_runner=track_a_particle_runner,
            data_dir=data_path,
            results_dir=results_path,
            simulation_config_path=resolved_sim_cfg,
            eleven_d_prior_config_path=resolved_11d_prior,
        )

        # 6. Strict RPT Update Gate (blocks surrogate / incomplete RPT before any update).
        interval_obs = interval_obs_map.get((int(start_rpt), int(end_rpt)))
        try:
            gated_obs = _enforce_rpt_update_gate(
                interval_obs, twin_rpt_info=twin_rpt_info, interval_label=interval_label
            )
        except ClosedLoopRPTGateError as exc:
            _write_json_atomic(
                summary_path,
                _base_summary(
                    "rpt_gate_blocked",
                    blocked_interval=[int(start_rpt), int(end_rpt)],
                    gate_error=str(exc),
                    track_a_aggregated=False,
                    eleven_d_reidentified=False,
                ),
            )
            raise

        # 7. Gate Passed -> Dual Update:
        # (7a) Track A SEI-2D + 9D TwinEstimator assimilation
        agg_payload = {
            "observation_source": gated_obs["observation_source"],
            "observables": gated_obs["observables"],
            "end_qv": gated_obs["end_qv"].tolist(),
            "end_qv_mask": gated_obs["end_qv_mask"],
        }
        if gated_obs.get("active_observables") is not None:
            agg_payload["active_observables"] = list(gated_obs["active_observables"])
        if gated_obs.get("obs_noise_scales") is not None:
            agg_payload["obs_noise_scales"] = dict(gated_obs["obs_noise_scales"])
        if gated_obs.get("observed_5d") is not None:
            agg_payload["observed_5d"] = gated_obs["observed_5d"]
            agg_payload["observed_5d_mask"] = gated_obs["observed_5d_mask"]
        if gated_obs.get("observed_pulse_r") is not None:
            agg_payload["observed_pulse_r"] = gated_obs["observed_pulse_r"]
        if gated_obs.get("observed_p2d_state") is not None:
            agg_payload["observed_p2d_state"] = gated_obs["observed_p2d_state"]
        if gated_obs.get("observed_p2d_std") is not None:
            agg_payload["observed_p2d_std"] = gated_obs["observed_p2d_std"]

        agg_report = dict(
            agg_fn(
                output_dir=track_a_dir,
                target_observation=agg_payload,
            )
        )
        raw_track_a_ckpt = agg_report.get("track_a_checkpoint_path") or agg_report.get("checkpoint_path")
        if not raw_track_a_ckpt:
            raise RuntimeError(
                "Track A aggregation returned neither 'track_a_checkpoint_path' nor 'checkpoint_path'"
            )
        next_track_a_ckpt = Path(str(raw_track_a_ckpt)).expanduser().resolve()

        # (7b) Conditional 11D re-identification on Twin's newly exported end_rpt native checkpoint
        exported_twin_ckpt = gated_obs["twin_checkpoint_path"]
        next_context = ctx_loader(exported_twin_ckpt)
        # Strict on intermediate milestones: single-RPT models must fail loudly when continuing.
        # At the terminal milestone only, opt-in terminal_unsupported_11d_policy='snapshot_0p1c'
        # records unsupported conditional phase honestly and falls back to snapshot SBI_0.1C.
        reid_kwargs = dict(
            context=next_context,
            observation_qv=gated_obs["end_observation_qv"],
            model_dir=resolved_11d_model,
            prior_config_path=resolved_11d_prior,
            mode=eleven_d_mode,
            draw_count=eleven_d_draw_count,
            draw_index=eleven_d_draw_index,
            seed=eleven_d_seed + idx + 1,
            device=eleven_d_device,
        )
        is_terminal_interval = idx == (len(pairs) - 1)
        cond_11d_status = "completed"
        cond_11d_reason: str | None = None
        try:
            next_11d = dict(infer_11d(**reid_kwargs))
        except EndpointConditionUnsupported as exc:
            if not (is_terminal_interval and terminal_unsupported_11d_policy == "snapshot_0p1c"):
                raise
            cond_11d_status = "unsupported_phase"
            cond_11d_reason = str(exc)
            next_11d = dict(
                infer_snapshot_11d_from_qv(
                    observation_qv=gated_obs["end_observation_qv"],
                    prior_config_path=resolved_11d_prior,
                    mode=eleven_d_mode,
                    draw_count=eleven_d_draw_count,
                    draw_index=eleven_d_draw_index,
                    seed=eleven_d_seed + idx + 1,
                    device=eleven_d_device,
                )
            )
            next_11d["conditional_11d_status"] = cond_11d_status
            next_11d["conditional_11d_unsupported_reason"] = cond_11d_reason

        # Persist updated 11D summary onto the Track A coordinator checkpoint when present on disk.
        if next_track_a_ckpt.is_file():
            updated_coord = TrackAClosedLoopCoordinator.load_checkpoint(next_track_a_ckpt)
            updated_coord.eleven_d_context = {
                "cell_id": cid,
                "rpt_cycle": int(end_rpt),
                "source_phase": str(next_11d.get("source_phase")),
                "eleven_d_source": str(next_11d.get("eleven_d_source", "conditional_sbi")),
                "sampling_coordinates_11d": next_11d.get("sampling_coordinates_11d"),
                "physical_values": next_11d.get("physical_values"),
            }
            updated_coord.save_checkpoint(next_track_a_ckpt)

        start_0p1c_cap = _extract_start_0p1c_capacity_ah(
            fwd_summary, fwd_dir=fwd_dir, start_rpt=int(start_rpt)
        )
        post_gate_metrics = _compute_post_gate_qv_metrics(
            fwd_dir=fwd_dir,
            end_observation_qv=gated_obs["end_observation_qv"],
            twin_end_cap_ah=twin_rpt_info.get("discharge_capacity_ah"),
        )
        ensemble_cap_summary = _extract_track_a_ensemble_capacity_summary(track_a_dir, next_track_a_ckpt)

        completed_intervals.append(
            {
                "interval": [int(start_rpt), int(end_rpt)],
                "initialization_mode": interval_init_mode,
                "action_first": [float(v) for v in schedules[idx][0]],
                "action_cycles": int(len(schedules[idx])),
                "eleven_d_before": current_11d,
                "seven_d_used": seven_d_info,
                "twin_nominal_forward": {
                    "output_dir": str(fwd_dir),
                    "status": fwd_summary.get("status"),
                    "start_0p1c_capacity_ah": start_0p1c_cap,
                    "discharge_capacity_ah": twin_rpt_info.get("discharge_capacity_ah"),
                    "nominal_soh": twin_rpt_info.get("nominal_soh"),
                    "soh_vs_anchor": twin_rpt_info.get("soh_vs_anchor"),
                    "full_rpt_protocol_complete": bool(twin_rpt_info.get("full_rpt_protocol_complete")),
                    "checkpoint_exported": bool(twin_rpt_info.get("checkpoint_exported")),
                },
                "exported_twin_checkpoint_path": str(exported_twin_ckpt),
                "rpt_gate_passed": True,
                "observation_source": gated_obs["observation_source"],
                "post_gate_comparison": post_gate_metrics,
                "track_a_ensemble_capacity_summary": ensemble_cap_summary,
                "track_a_update": agg_report,
                "conditional_11d_reidentification_status": cond_11d_status,
                "conditional_11d_unsupported_reason": cond_11d_reason,
                "eleven_d_after_reidentified": next_11d,
            }
        )

        # Roll forward strictly using Twin's updated beliefs and exported checkpoint.
        current_track_a_ckpt = next_track_a_ckpt
        current_twin_ckpt = exported_twin_ckpt
        current_context = next_context
        current_11d = next_11d
        current_qv = gated_obs["end_observation_qv"]

    final_summary = _base_summary(
        "completed",
        final_twin_checkpoint_path=str(current_twin_ckpt),
        final_track_a_checkpoint_path=(
            None if current_track_a_ckpt is None else str(current_track_a_ckpt)
        ),
        final_eleven_d=current_11d,
    )
    _write_json_atomic(summary_path, final_summary)
    return final_summary


def _load_simulated_and_real_qv_curves(
    interval_entry: Mapping[str, Any],
    *,
    cell_id: int,
    data_dir: Path,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    from mscc_simulation.arbitrary_rpt_runner import load_observation_qv

    end_rpt = int(interval_entry["interval"][1])
    real_qv: np.ndarray | None = None
    try:
        real_qv = load_observation_qv(data_dir, cell_id=int(cell_id), rpt_cycle=end_rpt)
    except FileNotFoundError:
        real_qv = None

    sim_qv: np.ndarray | None = None
    fwd_dir_raw = (interval_entry.get("twin_nominal_forward") or {}).get("output_dir")
    if fwd_dir_raw:
        rpt_file = Path(str(fwd_dir_raw)) / "terminal_nominal_rpt.json"
        if rpt_file.is_file():
            rpt_payload = json.loads(rpt_file.read_text(encoding="utf-8"))
            raw = (rpt_payload.get("qv_summary") or {}).get("model_encoded_qv")
            if raw is not None:
                arr = np.asarray(raw, dtype=np.float64)
                if arr.shape == (100, 2) and np.isfinite(arr).all():
                    sim_qv = arr
    return real_qv, sim_qv


def summarize_and_plot_rolling_capacity_gap(
    *,
    cell_id: int,
    run_dirs: Sequence[str | Path],
    output_dir: str | Path,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compare real LG MJ1 cell trajectory against rolling MSCC runs and plot in results/."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cid = int(cell_id)
    if not run_dirs:
        raise ValueError("provide at least one completed closed-loop run directory")
    data_path = Path(data_dir or data_root()).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    real_traj = load_lg_mj1_real_rpt_trajectory(cell_id=cid, data_dir=data_path)
    real_rpts: dict[int, dict[str, Any]] = real_traj["rpts"]
    real_cap_by_rpt: dict[int, float] = {
        int(k): float(v["capacity_ah"]) for k, v in real_rpts.items()
    }

    parsed_runs: list[dict[str, Any]] = []
    for raw_dir in run_dirs:
        rdir = Path(raw_dir).expanduser().resolve()
        summary_file = rdir / "closed_loop_summary.json"
        if not summary_file.is_file():
            raise FileNotFoundError(f"closed_loop_summary.json not found in {rdir}")
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        if int(payload["cell_id"]) != cid:
            raise ValueError(
                f"run {rdir} cell_id={payload['cell_id']} != requested cell_id={cid}"
            )
        if payload.get("status") != "completed":
            raise ValueError(
                f"run {rdir} status={payload.get('status')!r} != 'completed'"
            )
        rpt_cycles = [int(v) for v in payload["rpt_cycles"]]
        intervals = list(payload["intervals"])
        if not intervals:
            raise ValueError(f"run {rdir} contains no completed intervals")

        first_int = intervals[0]
        start_rpt = int(rpt_cycles[0])
        start_sim_cap = (first_int.get("twin_nominal_forward") or {}).get("start_0p1c_capacity_ah")
        if start_sim_cap is None:
            fwd_dir = Path(str((first_int.get("twin_nominal_forward") or {}).get("output_dir", "")))
            start_sim_cap = _extract_start_0p1c_capacity_ah(
                {}, fwd_dir=fwd_dir, start_rpt=start_rpt
            )

        points: list[dict[str, Any]] = []
        if start_sim_cap is not None and start_rpt in real_cap_by_rpt:
            q_real_s = real_cap_by_rpt[start_rpt]
            q_sim_s = float(start_sim_cap)
            points.append(
                {
                    "rpt_cycle": start_rpt,
                    "role": "initial_anchor",
                    "real_capacity_ah": q_real_s,
                    "sim_twin_capacity_ah": q_sim_s,
                    "gap_ah": q_sim_s - q_real_s,
                    "rel_error_pct": 100.0 * (q_sim_s - q_real_s) / q_real_s,
                    "track_a_mean_ah": None,
                    "track_a_q05_ah": None,
                    "track_a_q95_ah": None,
                    "voltage_rmse_mv": None,
                }
            )

        interval_metrics: list[dict[str, Any]] = []
        for entry in intervals:
            s_rpt, e_rpt = int(entry["interval"][0]), int(entry["interval"][1])
            twin_cap = (entry.get("twin_nominal_forward") or {}).get("discharge_capacity_ah")
            post_comp = entry.get("post_gate_comparison") or {}
            v_rmse_mv = post_comp.get("voltage_rmse_mv")
            if v_rmse_mv is None and e_rpt in real_cap_by_rpt:
                fwd_dir_raw = (entry.get("twin_nominal_forward") or {}).get("output_dir")
                real_qv_e, sim_qv_e = _load_simulated_and_real_qv_curves(
                    entry, cell_id=cid, data_dir=data_path
                )
                if real_qv_e is not None and sim_qv_e is not None:
                    v_rmse_mv = 1000.0 * float(
                        np.sqrt(np.mean(np.square(1.7 * (sim_qv_e[:, 1] - real_qv_e[:, 1]))))
                    )
            ens = entry.get("track_a_ensemble_capacity_summary")
            if ens is None:
                ta_ckpt = Path(str((entry.get("track_a_update") or {}).get("checkpoint_path", "")))
                if ta_ckpt.is_file():
                    ens = _extract_track_a_ensemble_capacity_summary(ta_ckpt.parent, ta_ckpt)
            q_real_e = real_cap_by_rpt.get(e_rpt)
            q_sim_e = None if twin_cap is None else float(twin_cap)
            gap = (
                None
                if q_real_e is None or q_sim_e is None
                else float(q_sim_e - q_real_e)
            )
            rel_pct = (
                None if gap is None or q_real_e in (None, 0.0) else 100.0 * gap / float(q_real_e)
            )
            points.append(
                {
                    "rpt_cycle": e_rpt,
                    "role": "endpoint_rpt",
                    "real_capacity_ah": q_real_e,
                    "sim_twin_capacity_ah": q_sim_e,
                    "gap_ah": gap,
                    "rel_error_pct": rel_pct,
                    "track_a_mean_ah": None if ens is None else float(ens["weighted_mean_ah"]),
                    "track_a_q05_ah": None if ens is None else float(ens["weighted_q05_ah"]),
                    "track_a_q95_ah": None if ens is None else float(ens["weighted_q95_ah"]),
                    "voltage_rmse_mv": v_rmse_mv,
                }
            )
            ta_up = entry.get("track_a_update") or {}
            sei_q = ta_up.get("exact_weighted_sei_quantiles") or {}
            sei_mean = ta_up.get("exact_weighted_sei_mean") or [None, None]
            interval_metrics.append(
                {
                    "interval": [s_rpt, e_rpt],
                    "action_first": entry.get("action_first"),
                    "action_cycles": entry.get("action_cycles"),
                    "start_sim_capacity_ah": (
                        (entry.get("twin_nominal_forward") or {}).get("start_0p1c_capacity_ah")
                    ),
                    "end_sim_capacity_ah": q_sim_e,
                    "real_end_capacity_ah": q_real_e,
                    "gap_ah": gap,
                    "abs_gap_ah": None if gap is None else abs(gap),
                    "rel_error_pct": rel_pct,
                    "voltage_rmse_mv": v_rmse_mv,
                    "track_a_ess": ta_up.get("ess"),
                    "track_a_did_resample": ta_up.get("did_resample"),
                    "sei_diffusivity_mean_log10": sei_mean[0],
                    "sei_molar_vol_mean_log10": sei_mean[1],
                    "sei_quantiles_log10": sei_q,
                    "conditional_11d_status": entry.get("conditional_11d_reidentification_status", "completed"),
                }
            )

        end_gaps = [abs(m["gap_ah"]) for m in interval_metrics if m["gap_ah"] is not None]
        parsed_runs.append(
            {
                "run_dir": str(rdir),
                "run_name": rdir.name,
                "start_rpt_cycle": start_rpt,
                "end_rpt_cycle": int(rpt_cycles[-1]),
                "rpt_cycles": rpt_cycles,
                "initial_initialization_mode": payload.get("initial_initialization_mode"),
                "points": points,
                "interval_metrics": interval_metrics,
                "endpoint_mae_ah": (None if not end_gaps else float(np.mean(end_gaps))),
                "endpoint_rmse_ah": (
                    None if not end_gaps else float(np.sqrt(np.mean(np.square(end_gaps))))
                ),
                "endpoint_max_abs_gap_ah": (None if not end_gaps else float(np.max(end_gaps))),
                "raw_intervals": intervals,
            }
        )

    parsed_runs.sort(key=lambda item: (item["start_rpt_cycle"], -len(item["rpt_cycles"]), item["run_name"]))

    # Figure 1: Main RPT-Capacity trajectory & signed gap plot across all start RPTs on same axes.
    main_fig_path = out_path / f"cell_{cid}_rolling_capacity_comparison.png"
    fig, (ax_cap, ax_gap) = plt.subplots(
        2,
        1,
        figsize=(11.0, 8.2),
        dpi=200,
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [2.2, 1.15]},
    )

    real_qv_rpts = sorted(k for k, v in real_rpts.items() if v.get("has_qv_curve"))
    real_qv_caps = [real_cap_by_rpt[k] for k in real_qv_rpts]
    if 0 in real_cap_by_rpt and real_qv_rpts:
        ax_cap.plot(
            [0, real_qv_rpts[0]],
            [real_cap_by_rpt[0], real_qv_caps[0]],
            linestyle="--",
            color="#555555",
            linewidth=1.5,
            zorder=2,
        )
        ax_cap.scatter(
            [0],
            [real_cap_by_rpt[0]],
            facecolors="white",
            edgecolors="#333333",
            marker="D",
            s=62,
            linewidths=1.8,
            zorder=4,
            label=f"Real Cell {cid} RPT0 Fresh Retention (scalar only: {real_cap_by_rpt[0]:.3f} Ah)",
        )
    ax_cap.plot(
        real_qv_rpts,
        real_qv_caps,
        color="#111111",
        marker="s",
        markersize=7.5,
        linewidth=2.5,
        zorder=5,
        label=f"Real Cell {cid} ({real_traj.get('protocol_history') or 'LG_MJ1'}) 0.1C RPT Baseline",
    )
    for rx, ry in zip(real_qv_rpts, real_qv_caps):
        ax_cap.annotate(
            f"{ry:.3f}",
            (rx, ry),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.5,
            color="#111111",
            fontweight="bold",
        )

    palette = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")
    markers = ("o", "^", "D", "v", "P", "X")
    ax_gap.axhline(0.0, color="#111111", linestyle="--", linewidth=1.3, zorder=1)

    for run_i, run in enumerate(parsed_runs):
        color = palette[run_i % len(palette)]
        marker = markers[run_i % len(markers)]
        pts = [p for p in run["points"] if p["sim_twin_capacity_ah"] is not None]
        xs = [p["rpt_cycle"] for p in pts]
        ys = [p["sim_twin_capacity_ah"] for p in pts]
        gaps = [p["gap_ah"] for p in pts]
        horizon_str = "->".join(str(c) for c in run["rpt_cycles"])
        lbl = f"Start RPT{run['start_rpt_cycle']} ({horizon_str}, MAE={run['endpoint_mae_ah']:.3f} Ah)"
        ax_cap.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            markersize=7.0 - 0.5 * min(run_i, 3),
            linewidth=2.0,
            alpha=0.92,
            zorder=4,
            label=lbl,
        )
        # Shade Track A weighted [q05, q95] ensemble capacity band at assimilated RPT milestones.
        band_x = [p["rpt_cycle"] for p in pts if p["track_a_q05_ah"] is not None and p["track_a_q95_ah"] is not None]
        band_lo = [p["track_a_q05_ah"] for p in pts if p["track_a_q05_ah"] is not None and p["track_a_q95_ah"] is not None]
        band_hi = [p["track_a_q95_ah"] for p in pts if p["track_a_q05_ah"] is not None and p["track_a_q95_ah"] is not None]
        if band_x:
            if len(band_x) >= 2:
                ax_cap.fill_between(band_x, band_lo, band_hi, color=color, alpha=0.14, zorder=2)
            for bx, blo, bhi in zip(band_x, band_lo, band_hi):
                ax_cap.plot([bx, bx], [blo, bhi], color=color, linewidth=1.2, alpha=0.65, zorder=3)

        ax_gap.plot(
            xs,
            gaps,
            color=color,
            marker=marker,
            markersize=6.5 - 0.5 * min(run_i, 3),
            linewidth=1.8,
            alpha=0.9,
            zorder=3,
            label=f"Start RPT{run['start_rpt_cycle']}",
        )
        for gx, gy, p in zip(xs, gaps, pts):
            if p["role"] == "endpoint_rpt" and run_i == 0 and p["rel_error_pct"] is not None:
                ax_gap.annotate(
                    f"{gy:+.3f} Ah\n({p['rel_error_pct']:+.1f}%)",
                    (gx, gy),
                    textcoords="offset points",
                    xytext=(0, 8 if gy >= 0 else -20),
                    ha="center",
                    fontsize=7.8,
                    color=color,
                )

    ax_cap.set_ylabel("0.1C Discharge Capacity [Ah]", fontsize=11)
    ax_cap.set_title(
        f"LG MJ1 Cell {cid} ({real_traj.get('protocol_history') or ''}) Rolling Closed-Loop MSCC vs Real RPT Trajectory",
        fontsize=12.5,
        fontweight="bold",
    )
    ax_cap.grid(True, linestyle=":", alpha=0.55)
    ax_cap.legend(loc="best", fontsize=8.5, frameon=True)

    ax_gap.set_xlabel("RPT Cycle Number", fontsize=11)
    ax_gap.set_ylabel("Capacity Gap\n(Q_sim - Q_real) [Ah]", fontsize=10.5)
    all_ticks = sorted(set(real_rpts.keys()) | {p["rpt_cycle"] for r in parsed_runs for p in r["points"]})
    ax_gap.set_xticks(all_ticks)
    ax_gap.grid(True, linestyle=":", alpha=0.55)
    ax_gap.legend(loc="best", fontsize=8.3, ncol=min(4, max(1, len(parsed_runs))), frameon=True)

    fig.savefig(main_fig_path, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Endpoint 0.1C Q-V curve overlays (longest rolling run) + Track A SEI-2D assimilation diagnostics.
    diag_fig_path = out_path / f"cell_{cid}_qv_and_track_a_diagnostics.png"
    primary_run = max(parsed_runs, key=lambda r: (len(r["interval_metrics"]), -r["start_rpt_cycle"]))
    primary_intervals = primary_run["raw_intervals"]
    n_iv = len(primary_intervals)
    n_cols = max(2, n_iv)
    fig2 = plt.figure(figsize=(3.8 * n_cols, 7.2), dpi=180)
    gs = fig2.add_gridspec(2, n_cols, hspace=0.35, wspace=0.28)
    for i, entry in enumerate(primary_intervals):
        ax_qv = fig2.add_subplot(gs[0, i])
        e_rpt = int(entry["interval"][1])
        real_qv_e, sim_qv_e = _load_simulated_and_real_qv_curves(
            entry, cell_id=cid, data_dir=data_path
        )
        if real_qv_e is not None:
            ax_qv.plot(
                3.5 * real_qv_e[:, 0],
                2.5 + 1.7 * real_qv_e[:, 1],
                color="#111111",
                linewidth=2.0,
                label=f"Real RPT{e_rpt}",
            )
        if sim_qv_e is not None:
            ax_qv.plot(
                3.5 * sim_qv_e[:, 0],
                2.5 + 1.7 * sim_qv_e[:, 1],
                color="#1f77b4",
                linestyle="--",
                linewidth=1.8,
                label=f"Twin RPT{e_rpt}",
            )
        m_row = primary_run["interval_metrics"][i]
        v_str = f"{m_row['voltage_rmse_mv']:.1f} mV" if m_row["voltage_rmse_mv"] is not None else "n/a"
        dq_str = f"{m_row['gap_ah']:+.3f} Ah" if m_row["gap_ah"] is not None else "n/a"
        ax_qv.set_title(f"RPT{entry['interval'][0]}->{e_rpt}\nRMSE={v_str}, dQ={dq_str}", fontsize=9.5)
        ax_qv.set_xlabel("Capacity [Ah]", fontsize=8.5)
        if i == 0:
            ax_qv.set_ylabel("Terminal Voltage [V]", fontsize=9.0)
        ax_qv.grid(True, linestyle=":", alpha=0.5)
        ax_qv.legend(loc="best", fontsize=7.5)

    # Bottom row: SEI-2D parameter evolution and capacity error across ALL runs.
    mid_col = max(1, n_cols // 2)
    ax_sei = fig2.add_subplot(gs[1, :mid_col])
    ax_ess = fig2.add_subplot(gs[1, mid_col:])
    for run_i, run in enumerate(parsed_runs):
        color = palette[run_i % len(palette)]
        marker = markers[run_i % len(markers)]
        xs = [m["interval"][1] for m in run["interval_metrics"]]
        dsei = [m["sei_diffusivity_mean_log10"] for m in run["interval_metrics"]]
        ess = [m["track_a_ess"] for m in run["interval_metrics"]]
        if all(v is not None for v in dsei):
            ax_sei.plot(xs, dsei, color=color, marker=marker, label=f"Start RPT{run['start_rpt_cycle']}")
        if all(v is not None for v in ess):
            ax_ess.plot(xs, ess, color=color, marker=marker, label=f"Start RPT{run['start_rpt_cycle']}")
    ax_sei.set_title("Track A Posterior Mean: log10(sei_lithium_diffusivity)", fontsize=10)
    ax_sei.set_xlabel("Assimilated RPT Cycle", fontsize=9)
    ax_sei.set_ylabel("log10 Value", fontsize=9)
    ax_sei.grid(True, linestyle=":", alpha=0.5)
    ax_sei.legend(loc="best", fontsize=8)

    ax_ess.set_title("Track A Particle Filter Effective Sample Size (ESS)", fontsize=10)
    ax_ess.set_xlabel("Assimilated RPT Cycle", fontsize=9)
    ax_ess.set_ylabel("ESS", fontsize=9)
    ax_ess.grid(True, linestyle=":", alpha=0.5)
    ax_ess.legend(loc="best", fontsize=8)

    fig2.suptitle(
        f"LG MJ1 Cell {cid}: Endpoint 0.1C Q-V Profiles & Track A SEI-2D Assimilation Diagnostics",
        fontsize=11.5,
        fontweight="bold",
    )
    fig2.savefig(diag_fig_path, bbox_inches="tight")
    plt.close(fig2)

    serializable_runs = [
        {k: v for k, v in r.items() if k != "raw_intervals"}
        for r in parsed_runs
    ]
    summary_payload = {
        "schema_version": 1,
        "purpose": "lg_mj1_rolling_closed_loop_capacity_gap_comparison",
        "cell_id": cid,
        "protocol_history": real_traj.get("protocol_history"),
        "real_trajectory": real_rpts,
        "runs": serializable_runs,
        "figures": {
            "rolling_capacity_comparison_png": str(main_fig_path),
            "qv_and_track_a_diagnostics_png": str(diag_fig_path),
        },
        "noise_calibrated_from_hardware": False,
        "track_b_status": "frozen",
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
    }
    summary_json_path = out_path / "capacity_gap_comparison_summary.json"
    _write_json_atomic(summary_json_path, summary_payload)

    md_lines = [
        f"# LG MJ1 Cell {cid} ({real_traj.get('protocol_history') or ''}) 多起点滚动闭环容量对照",
        "",
        "- **注意**：M/D/H 协议已改写至 4D MSCC 充电包络（`exact_waveform_match=false`），观测噪声沿用未标定 `uncalibrated_fisher_ruler_fallback`（`noise_calibrated_from_hardware=false`），全局 Track B 继续冻结（`track_b_status=\"frozen\"`），不输出参数真值或科学通过判定（`parameter_truth_available=false`, `verdict_emitted=false`）。",
        "",
        "## 图表产物",
        "",
        f"- 主容量对比与差值图：[`{main_fig_path.name}`]({main_fig_path.name})",
        f"- 终点 0.1C Q–V 与 Track A 诊断图：[`{diag_fig_path.name}`]({diag_fig_path.name})",
        f"- 结构化数值摘要：[`{summary_json_path.name}`]({summary_json_path.name})",
        "",
        "## 各起点滚动仿真终点容量 vs 实测对比",
        "",
        "| 滚动起点 | 区间 | MSCC 动作 `[C1,C2,C3,C4]` | 实测容量 [Ah] | Twin 仿真 [Ah] | 偏差 `Q_sim - Q_real` [Ah] | 相对误差 [%] | 0.1C Q-V RMSE [mV] |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in serializable_runs:
        for m in run["interval_metrics"]:
            iv = f"RPT{m['interval'][0]}->{m['interval'][1]}"
            act = str(m.get("action_first") or "")
            q_r = "n/a" if m["real_end_capacity_ah"] is None else f"{m['real_end_capacity_ah']:.4f}"
            q_s = "n/a" if m["end_sim_capacity_ah"] is None else f"{m['end_sim_capacity_ah']:.4f}"
            gap = "n/a" if m["gap_ah"] is None else f"{m['gap_ah']:+.4f}"
            rel = "n/a" if m["rel_error_pct"] is None else f"{m['rel_error_pct']:+.2f}%"
            rmse = "n/a" if m["voltage_rmse_mv"] is None else f"{m['voltage_rmse_mv']:.2f}"
            md_lines.append(
                f"| Start RPT{run['start_rpt_cycle']} | {iv} | `{act}` | {q_r} | {q_s} | {gap} | {rel} | {rmse} |"
            )
    (out_path / "README.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_payload
