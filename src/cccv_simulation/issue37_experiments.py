"""Consistency and local-LAM paired experiments for Issue #37."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.issue37_twin import (
    BranchModel,
    CURRENT_INPUT,
    FRACTION_INPUT,
    LAM_PARAMETER,
    build_branch_model,
    build_cell_runtime_components,
    CoupledSystem,
    initial_branch_states,
    pack_combined_state,
    unpack_branch_states,
)
from cccv_simulation.rpt_protocol import cycle_step_list
from configs.cell_specs.lg_mj1_spec import AREA, L_N, L_P, L_S


DEFAULT_CHECKPOINT_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/"
    "cell_55/rpt_200/continuation_tail/endpoint_checkpoint.json"
)
DEFAULT_ARCHIVE_CYCLE201_RELATIVE = Path(
    "MSCC/joule_mj1_cccv_stage_a_uniform_native/stage_a_cccv_18cells/"
    "cell_55/rpt_300/m_cycle_201.json"
)
NOMINAL_CAPACITY_AH = 3.5
HOLD_DURATION_S = 48 * 3600


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite scientific output: {path}")
    tmp = path.with_name(f".{path.name}.pending.{os.getpid()}")
    tmp.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _summary_stats(array: np.ndarray) -> dict[str, Any]:
    values = np.asarray(array, dtype=float).reshape(-1)
    if values.size == 0:
        return {"size": 0}
    result = {
        "size": int(values.size),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
    if values.size > 1:
        result["values"] = values.tolist()
    return result


@dataclass
class ArmSpec:
    name: str
    weights: list[float]
    lam_values: list[float]
    contact_resistances_ohm_m2: list[float] | None = None

    def contact_resistances(self) -> list[float]:
        if self.contact_resistances_ohm_m2 is None:
            return [0.0] * len(self.weights)
        if len(self.contact_resistances_ohm_m2) != len(self.weights):
            raise ValueError("contact resistances must match branch weights")
        return [float(v) for v in self.contact_resistances_ohm_m2]

    def record(self, base_lam: float) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": list(self.weights),
            "lam_values_mol_per_s": list(self.lam_values),
            "lam_log10": [math.log10(v) for v in self.lam_values],
            "lam_ratio_to_base": [v / base_lam for v in self.lam_values],
            "area_weighted_mean_lam": float(
                sum(w * k for w, k in zip(self.weights, self.lam_values))
            ),
            "contact_resistances_ohm_m2": self.contact_resistances(),
        }


class TwinExperiment:
    def __init__(
        self,
        *,
        checkpoint: Any,
        protocol_history: str,
        arm: ArmSpec,
        comps: Mapping[str, Any],
        data_root: Path,
        repo_root: Path,
    ):
        self.checkpoint = checkpoint
        self.protocol_history = protocol_history
        self.arm = arm
        self.comps = comps
        self.data_root = data_root
        self.repo_root = repo_root
        self.base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
        if abs(sum(arm.weights) - 1.0) > 1e-12:
            raise ValueError("arm weights must sum to 1")
        if len(arm.weights) != len(arm.lam_values):
            raise ValueError("weights and lam_values must have equal length")
        self.total_fraction = float(checkpoint.boundary.accessible_fraction)
        self.branches: list[BranchModel] = []
        for index, (weight, lam) in enumerate(zip(arm.weights, arm.lam_values)):
            values = comps["candidate"].parameter_values.copy()
            values.update({LAM_PARAMETER: float(lam)})
            branch = build_branch_model(
                name=f"{arm.name}_b{index}",
                parameter_values=values,
                fraction=float(weight * self.total_fraction),
                equation_diagnostic=comps["equation_diagnostic"],
                var_pts=comps["var_pts"],
                solver_cfg=comps["solver_cfg"],
                data_root=data_root,
                repo_root=repo_root,
            )
            self.branches.append(branch)
        self.n_branches = len(self.branches)
        fractions = [float(w * self.total_fraction) for w in arm.weights]
        initial_states, mapping = initial_branch_states(
            checkpoint=checkpoint,
            branches=self.branches,
            target_fractions=fractions,
        )
        self.initial_branch_states = initial_states
        self.mapping = mapping
        self.X, self.Z = pack_combined_state(initial_states, q_ah=0.0)
        self.systems: dict[tuple[str, str], Any] = {}
        self.initial_diagnostics = self.diagnostics()
        self.model_time_s = 0.0
        self.cumulative_discharge_ah = 0.0
        self.phase_records: list[dict[str, Any]] = []

    def _system(self, mode: str, direction: str) -> Any:
        key = (mode, direction)
        if key not in self.systems:
            self.systems[key] = CoupledSystem(
                self.branches,
                solver_cfg=self.comps["solver_cfg"],
                mode=mode,
                direction=direction,
                contact_resistances=self.arm.contact_resistances(),
                area_weights=[float(w) for w in self.arm.weights],
            )
        return self.systems[key]

    def diagnostics(self) -> dict[str, Any]:
        n_branches = len(self.branches)
        y = np.concatenate([self.X, self.Z])
        branch_states, q_ah, currents = unpack_branch_states(y, n_branches=n_branches)
        result: dict[str, Any] = {
            "q_ah_state": float(q_ah),
            "branches": [],
        }
        total_li = 0.0
        total_li_lost = 0.0
        total_electrolyte_li = 0.0
        total_pore_m3 = 0.0
        for index, branch in enumerate(self.branches):
            system = self._system_for_diagnostics()
            current = float(currents[index])
            voltage = float(branch.voltage_fn(0.0, branch_states[index], current, branch.fraction))
            branch_diag: dict[str, Any] = {
                "name": branch.name,
                "fraction": branch.fraction,
                "weight": self.arm.weights[index],
                "lam_value": branch.lam_value,
                "current_a": current,
                "voltage_v": voltage,
                "variables": {},
            }
            # Diagnostic functions live on any built system's diag_fns; use the
            # branch model directly to stay independent of system mode.
            for var_name, fn in branch.diagnostic_fns.items():
                raw = np.asarray(fn(0.0, branch_states[index], current, branch.fraction), dtype=float).reshape(-1)
                branch_diag["variables"][var_name] = _summary_stats(raw)
            variables = branch_diag["variables"]
            if "Total lithium [mol]" in variables:
                total_li += float(variables["Total lithium [mol]"]["mean"])
            if "Total lithium lost [mol]" in variables:
                total_li_lost += float(variables["Total lithium lost [mol]"]["mean"])
            if "Total lithium in electrolyte [mol]" in variables:
                total_electrolyte_li += float(
                    variables["Total lithium in electrolyte [mol]"]["mean"]
                )
            if all(
                name in variables
                for name in (
                    "Negative electrode porosity",
                    "Separator porosity",
                    "Positive electrode porosity",
                )
            ):
                eps_n = float(variables["Negative electrode porosity"]["mean"])
                eps_s = float(variables["Separator porosity"]["mean"])
                eps_p = float(variables["Positive electrode porosity"]["mean"])
                total_pore_m3 += branch.fraction * AREA * (
                    L_N * eps_n + L_S * eps_s + L_P * eps_p
                )
            result["branches"].append(branch_diag)
        result["total_lithium_mol"] = float(total_li)
        result["total_lithium_lost_mol"] = float(total_li_lost)
        result["total_electrolyte_lithium_mol"] = float(total_electrolyte_li)
        result["accessible_pore_volume_m3"] = float(total_pore_m3)
        total_current = float(sum(item["current_a"] for item in result["branches"]))
        result["total_current_a"] = total_current
        if abs(total_current) > 1e-9:
            for item in result["branches"]:
                item["current_share"] = float(item["current_a"] / total_current)
        else:
            for item in result["branches"]:
                item["current_share"] = None
        return result

    def _system_for_diagnostics(self) -> Any:
        # BranchModel already exposes all diagnostic CasADi functions directly.
        return None

    def _run_generic_phase(
        self,
        *,
        phase_label: str,
        mode: str,
        direction: str,
        p_values: tuple[float, float],
        max_duration_s: float,
        event_expected: bool,
        t_eval: np.ndarray | None = None,
        metadata: Mapping[str, Any] | None = None,
        fractions: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        system = self._system(mode, direction)
        q_start = float(self.X[-1])
        stage_start = time.perf_counter()
        result = system.solve_phase(
            X0=self.X,
            Z0=self.Z,
            p_values=p_values,
            direction=direction,
            max_duration_s=max_duration_s,
            t_eval=t_eval,
            fractions=fractions,
        )
        result_wall = time.perf_counter() - stage_start
        if result["status"] != "completed":
            raise RuntimeError(f"{phase_label} solver failed: flag={result['flag']}")
        if event_expected and not result["event_completed"]:
            raise RuntimeError(f"{phase_label} did not complete its registered event")
        y = result["final_y"]
        self.X = np.asarray(y[: system.n_rhs], dtype=float).copy()
        self.Z = np.asarray(y[system.n_rhs:], dtype=float).copy()
        self.model_time_s += float(result["duration_s"])
        q_end = float(self.X[-1])
        dq_mah = (q_end - q_start) * 1000.0
        diag = self.diagnostics()
        record = {
            "phase": phase_label,
            "mode": mode,
            "direction": direction,
            "p_values": [float(v) for v in p_values],
            "status": result["status"],
            "termination": result["termination"],
            "event_completed": result["event_completed"],
            "duration_s": float(result["duration_s"]),
            "wall_time_s": float(result["wall_time_s"]),
            "outer_wall_time_s": float(result_wall),
            "dq_mah": float(dq_mah),
            "final_event_values": result["event_values"],
            "fractions": result.get("fractions"),
            "diagnostics": diag,
        }
        if metadata:
            record.update(metadata)
        self.phase_records.append(record)
        return record

    def run_cycle(self, cycle_number: int, protocol_code: str) -> dict[str, Any]:
        phases = []
        discharge_mah = 0.0
        charge_mah = 0.0
        cycle_start = time.perf_counter()
        for spec in cycle_step_list(protocol_code):
            if spec["control"] == "CC":
                current = (-1.0 if spec["direction"] == "charge" else 1.0) * float(
                    spec["c_rate"]
                ) * NOMINAL_CAPACITY_AH
                p_values = (current, float(spec["until_voltage_v"]))
                mode = "CC"
            else:
                p_values = (
                    float(spec["voltage_v"]),
                    float(spec["until_current_c_rate"]) * NOMINAL_CAPACITY_AH,
                )
                mode = "CV"
            record = self._run_generic_phase(
                phase_label=spec["phase"],
                mode=mode,
                direction=spec["direction"],
                p_values=p_values,
                max_duration_s=HOLD_DURATION_S,
                event_expected=True,
                t_eval=np.array([0.0, HOLD_DURATION_S]),
                metadata={"cycle_number": cycle_number, "protocol_code": protocol_code},
            )
            if spec["direction"] == "discharge":
                discharge_mah += record["dq_mah"]
            else:
                charge_mah += -record["dq_mah"]
            phases.append(record)
        return {
            "cycle_number": int(cycle_number),
            "protocol_code": protocol_code,
            "status": "completed",
            "discharge_capacity_mah": float(discharge_mah),
            "charge_capacity_mah": float(charge_mah),
            "wall_time_s": float(time.perf_counter() - cycle_start),
            "phases": phases,
            "end_diagnostics": self.diagnostics(),
        }

    def run_rest(self, duration_s: float, *, label: str = "rest") -> dict[str, Any]:
        return self._run_generic_phase(
            phase_label=label,
            mode="CC",
            direction="charge",
            p_values=(0.0, 10.0),
            max_duration_s=float(duration_s),
            event_expected=False,
            t_eval=np.array([0.0, float(duration_s)]),
        )

    def save_state(self, path: Path) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"refusing to overwrite state file: {path}")
        np.savez(
            path,
            X=self.X,
            Z=self.Z,
            q_ah=np.array([float(self.X[-1])]),
            model_time_s=np.array([float(self.model_time_s)]),
            cumulative_discharge_ah=np.array([float(self.cumulative_discharge_ah)]),
        )
        return {"path": str(path), "n_rhs": int(self.X.size), "n_alg": int(self.Z.size)}

    def load_state(self, path: Path) -> dict[str, Any]:
        payload = np.load(path)
        if payload["X"].size != self.X.size or payload["Z"].size != self.Z.size:
            raise ValueError("saved state size does not match runner")
        self.X = np.asarray(payload["X"], dtype=float).reshape(-1)
        self.Z = np.asarray(payload["Z"], dtype=float).reshape(-1)
        self.model_time_s = float(payload["model_time_s"][0])
        self.cumulative_discharge_ah = float(payload["cumulative_discharge_ah"][0])
        return {"path": str(path), "model_time_s": self.model_time_s}


def build_shared_components(
    checkpoint: Any, *, protocol_history: str, data_root: Path, repo_root: Path
) -> dict[str, Any]:
    return build_cell_runtime_components(
        checkpoint,
        protocol_history=protocol_history,
        data_root=data_root,
        repo_root=repo_root,
    )


def _branch_state_arrays(y: np.ndarray, n_branches: int) -> list[np.ndarray]:
    states, _, _ = unpack_branch_states(y, n_branches=n_branches)
    return states


def _phase_comparison(record_a: Mapping[str, Any], record_b: Mapping[str, Any]) -> dict[str, Any]:
    da = record_a["diagnostics"]
    db = record_b["diagnostics"]
    va = [b["voltage_v"] for b in da["branches"]]
    vb = [b["voltage_v"] for b in db["branches"]]
    return {
        "phase": record_a["phase"],
        "duration_a_s": record_a["duration_s"],
        "duration_b_s": record_b["duration_s"],
        "duration_abs_diff_s": abs(record_a["duration_s"] - record_b["duration_s"]),
        "dq_abs_diff_mah": abs(record_a["dq_mah"] - record_b["dq_mah"]),
        "voltage_a_v": va,
        "voltage_b_v": vb,
        "voltage_max_abs_diff_v": max(abs(x - y) for x, y in zip(va, vb)),
        "event_completed_a": record_a["event_completed"],
        "event_completed_b": record_b["event_completed"],
    }


def _archive_cycle201_comparison(
    archive_path: Path, p0_cycle: Mapping[str, Any]
) -> dict[str, Any] | None:
    if not archive_path.is_file():
        return None
    archived = json.loads(archive_path.read_text(encoding="utf-8"))
    steps = (archived.get("forward") or {}).get("step_results") or []
    archive_by_phase = {str(step.get("phase")): step for step in steps}
    rows = []
    for phase in p0_cycle["phases"]:
        entry = archive_by_phase.get(phase["phase"])
        if entry is None:
            continue
        archived_dq = float(entry.get("discharge_capacity_change_ah", 0.0)) * 1000.0
        archived_dur = float(entry["end_time_s"]) - float(entry["start_time_s"])
        rows.append(
            {
                "phase": phase["phase"],
                "archived_duration_s": archived_dur,
                "model_duration_s": phase["duration_s"],
                "duration_abs_diff_s": abs(archived_dur - phase["duration_s"]),
                "archived_dq_mah": archived_dq,
                "model_dq_mah": phase["dq_mah"],
                "dq_abs_diff_mah": abs(archived_dq - phase["dq_mah"]),
                "archived_end_voltage_v": float(entry.get("end_voltage_v", 0.0)),
                "model_end_voltage_v": phase["diagnostics"]["branches"][0]["voltage_v"],
            }
        )
    return {
        "archive_path": str(archive_path),
        "phases": rows,
        "max_duration_abs_diff_s": max(r["duration_abs_diff_s"] for r in rows) if rows else None,
        "max_dq_abs_diff_mah": max(r["dq_abs_diff_mah"] for r in rows) if rows else None,
    }


def run_consistency_experiment(
    *,
    checkpoint: Any,
    checkpoint_path: Path,
    protocol_history: str,
    comps: Mapping[str, Any],
    data_root: Path,
    repo_root: Path,
    results_root: Path,
    output_dir: Path,
    archive_cycle201_path: Path | None = None,
) -> dict[str, Any]:
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    output_dir.mkdir(parents=True, exist_ok=False)
    p0_spec = ArmSpec("p0_single", [1.0], [base_lam])
    p1_spec = ArmSpec("p1_twin_equal", [0.8, 0.2], [base_lam, base_lam])
    started = time.perf_counter()
    p0 = TwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=p0_spec,
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    p1 = TwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=p1_spec,
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    build_wall = time.perf_counter() - started
    p0_cycle = p0.run_cycle(201, "M")
    p1_cycle = p1.run_cycle(201, "M")
    phase_rows = [
        _phase_comparison(a, b)
        for a, b in zip(p0_cycle["phases"], p1_cycle["phases"])
    ]
    p0_final_y = np.concatenate([p0.X, p0.Z])
    p1_final_y = np.concatenate([p1.X, p1.Z])
    p0_states = _branch_state_arrays(p0_final_y, 1)
    p1_states = _branch_state_arrays(p1_final_y, 2)
    state_diffs = {
        "branch_a_vs_p0_max_abs": float(np.max(np.abs(p1_states[0] - p0_states[0]))),
        "branch_b_vs_p0_max_abs": float(np.max(np.abs(p1_states[1] - p0_states[0]))),
        "branch_a_vs_branch_b_max_abs": float(np.max(np.abs(p1_states[0] - p1_states[1]))),
        "p0_initial_mapped_state": p0.initial_branch_states[0].tolist()[:5],
    }
    diag0 = p0_cycle["end_diagnostics"]
    diag1 = p1_cycle["end_diagnostics"]
    # Symmetry/current share error.
    current_share_errors = []
    for branch, weight in zip(diag1["branches"], [0.8, 0.2]):
        current_share_errors.append(abs(float(branch["current_share"]) - weight))
    consistency = {
        "phase_rows": phase_rows,
        "max_duration_abs_diff_s": max(r["duration_abs_diff_s"] for r in phase_rows),
        "max_dq_abs_diff_mah": max(r["dq_abs_diff_mah"] for r in phase_rows),
        "max_voltage_abs_diff_v": max(r["voltage_max_abs_diff_v"] for r in phase_rows),
        "p0_cycle_discharge_capacity_mah": p0_cycle["discharge_capacity_mah"],
        "p1_cycle_discharge_capacity_mah": p1_cycle["discharge_capacity_mah"],
        "cycle_capacity_abs_diff_mah": abs(
            p0_cycle["discharge_capacity_mah"] - p1_cycle["discharge_capacity_mah"]
        ),
        "p0_charge_capacity_mah": p0_cycle["charge_capacity_mah"],
        "p1_charge_capacity_mah": p1_cycle["charge_capacity_mah"],
        "state_diffs": state_diffs,
        "current_share_max_abs_error": max(current_share_errors),
        "total_lithium_p0_mol": diag0["total_lithium_mol"],
        "total_lithium_p1_mol": diag1["total_lithium_mol"],
        "total_lithium_abs_diff_mol": abs(diag0["total_lithium_mol"] - diag1["total_lithium_mol"]),
        "total_electrolyte_lithium_p0_mol": diag0["total_electrolyte_lithium_mol"],
        "total_electrolyte_lithium_p1_mol": diag1["total_electrolyte_lithium_mol"],
        "total_electrolyte_lithium_abs_diff_mol": abs(
            diag0["total_electrolyte_lithium_mol"] - diag1["total_electrolyte_lithium_mol"]
        ),
        "pore_volume_p0_m3": diag0["accessible_pore_volume_m3"],
        "pore_volume_p1_m3": diag1["accessible_pore_volume_m3"],
        "pore_volume_abs_diff_m3": abs(
            diag0["accessible_pore_volume_m3"] - diag1["accessible_pore_volume_m3"]
        ),
        "p0_initial_lithium_mol": p0.initial_diagnostics["total_lithium_mol"],
        "p0_initial_pore_volume_m3": p0.initial_diagnostics["accessible_pore_volume_m3"],
        "p1_initial_lithium_mol": p1.initial_diagnostics["total_lithium_mol"],
        "p1_initial_pore_volume_m3": p1.initial_diagnostics["accessible_pore_volume_m3"],
    }
    # Rest check.
    p0_rest = p0.run_rest(1800.0, label="rest_1800s")
    p1_rest = p1.run_rest(1800.0, label="rest_1800s")
    rest_comparison = _phase_comparison(p0_rest, p1_rest)
    rest_comparison.update(
        {
            "p0_dq_mah": p0_rest["dq_mah"],
            "p1_dq_mah": p1_rest["dq_mah"],
            "p0_final_current_a": p0_rest["diagnostics"]["branches"][0]["current_a"],
            "p1_final_branch_currents_a": [
                b["current_a"] for b in p1_rest["diagnostics"]["branches"]
            ],
            "p1_current_share_max_abs_error": max(
                abs(float(b["current_share"]) - w) if b["current_share"] is not None else 0.0
                for b, w in zip(p1_rest["diagnostics"]["branches"], [0.8, 0.2])
            ),
        }
    )
    # Reload check: save, rebuild fresh runner with same arm and load state, then
    # compare a further rest continuation against the uninterrupted runner.
    state_dir = output_dir / "reload_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    p0_state_path = state_dir / "p0_after_rest.npz"
    p1_state_path = state_dir / "p1_after_rest.npz"
    p0.save_state(p0_state_path)
    p1.save_state(p1_state_path)
    reload_started = time.perf_counter()
    p0_reloaded = TwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=p0_spec,
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    p1_reloaded = TwinExperiment(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=p1_spec,
        comps=comps,
        data_root=data_root,
        repo_root=repo_root,
    )
    p0_reloaded.load_state(p0_state_path)
    p1_reloaded.load_state(p1_state_path)
    reload_build_s = time.perf_counter() - reload_started
    p0_cont = p0.run_rest(600.0, label="post_reload_rest_600s")
    p0_reload_cont = p0_reloaded.run_rest(600.0, label="post_reload_rest_600s")
    p1_cont = p1.run_rest(600.0, label="post_reload_rest_600s")
    p1_reload_cont = p1_reloaded.run_rest(600.0, label="post_reload_rest_600s")
    reload_report = {
        "reload_build_wall_s": reload_build_s,
        "p0_state_max_abs_diff": float(
            np.max(np.abs(np.concatenate([p0.X, p0.Z]) - np.concatenate([p0_reloaded.X, p0_reloaded.Z])))
        ),
        "p1_state_max_abs_diff": float(
            np.max(np.abs(np.concatenate([p1.X, p1.Z]) - np.concatenate([p1_reloaded.X, p1_reloaded.Z])))
        ),
        "p0_duration_abs_diff_s": abs(p0_cont["duration_s"] - p0_reload_cont["duration_s"]),
        "p1_duration_abs_diff_s": abs(p1_cont["duration_s"] - p1_reload_cont["duration_s"]),
        "p0_dq_abs_diff_mah": abs(p0_cont["dq_mah"] - p0_reload_cont["dq_mah"]),
        "p1_dq_abs_diff_mah": abs(p1_cont["dq_mah"] - p1_reload_cont["dq_mah"]),
    }
    archive_report = (
        _archive_cycle201_comparison(archive_cycle201_path, p0_cycle)
        if archive_cycle201_path is not None
        else None
    )
    thresholds = {
        "max_duration_abs_diff_s": 0.05,
        "max_dq_abs_diff_mah": 0.01,
        "max_voltage_abs_diff_v": 1e-4,
        "current_share_max_abs_error": 1e-4,
        "total_lithium_abs_diff_mol": 1e-8,
        "total_electrolyte_lithium_abs_diff_mol": 1e-8,
        "pore_volume_abs_diff_m3": 1e-12,
        "reload_state_max_abs_diff": 1e-12,
        "reload_duration_abs_diff_s": 1e-6,
        "reload_dq_abs_diff_mah": 1e-6,
    }
    gates = {
        "events_all_completed": all(
            row["event_completed_a"] and row["event_completed_b"] for row in phase_rows
        ),
        "duration": consistency["max_duration_abs_diff_s"] <= thresholds["max_duration_abs_diff_s"],
        "capacity": consistency["max_dq_abs_diff_mah"] <= thresholds["max_dq_abs_diff_mah"],
        "voltage": consistency["max_voltage_abs_diff_v"] <= thresholds["max_voltage_abs_diff_v"],
        "current_share": consistency["current_share_max_abs_error"]
        <= thresholds["current_share_max_abs_error"],
        "total_lithium": consistency["total_lithium_abs_diff_mol"]
        <= thresholds["total_lithium_abs_diff_mol"],
        "electrolyte_lithium": consistency["total_electrolyte_lithium_abs_diff_mol"]
        <= thresholds["total_electrolyte_lithium_abs_diff_mol"],
        "pore_volume": consistency["pore_volume_abs_diff_m3"]
        <= thresholds["pore_volume_abs_diff_m3"],
        "rest_completed": p0_rest["status"] == "completed" and p1_rest["status"] == "completed",
        "reload_state": max(
            reload_report["p0_state_max_abs_diff"], reload_report["p1_state_max_abs_diff"]
        )
        <= thresholds["reload_state_max_abs_diff"],
        "reload_duration": max(
            reload_report["p0_duration_abs_diff_s"], reload_report["p1_duration_abs_diff_s"]
        )
        <= thresholds["reload_duration_abs_diff_s"],
        "reload_capacity": max(
            reload_report["p0_dq_abs_diff_mah"], reload_report["p1_dq_abs_diff_mah"]
        )
        <= thresholds["reload_dq_abs_diff_mah"],
    }
    passed = bool(all(gates.values()))
    payload = {
        "schema_version": 1,
        "experiment": "issue37_p0_p1_twin_branch_consistency",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "passed" if passed else "failed",
        "passed": passed,
        "gates": gates,
        "thresholds": thresholds,
        "checkpoint": str(checkpoint_path),
        "protocol_history": protocol_history,
        "cell_id": int(comps["cell_id"]),
        "rpt_cycle": int(comps["rpt_cycle"]),
        "base_lam_value": base_lam,
        "arms": {
            "p0": p0_spec.record(base_lam),
            "p1": p1_spec.record(base_lam),
        },
        "handoff_mapping": p0.mapping,
        "build_wall_s": build_wall,
        "consistency_cycle201": consistency,
        "rest_comparison": rest_comparison,
        "reload_comparison": reload_report,
        "archive_cycle201_comparison": archive_report,
        "p0_cycle201": p0_cycle,
        "p1_cycle201": p1_cycle,
    }
    _write_json(output_dir / "consistency_report.json", payload)
    lines = [
        "# Issue #37 P0/P1 twin-branch consistency report",
        "",
        f"- Status: **{payload['status']}**",
        f"- Cell {comps['cell_id']}, RPT{comps['rpt_cycle']} checkpoint; protocol {protocol_history}; cycle 201 M + 1800 s rest + 600 s reload continuation.",
        f"- P1 fractions: 0.8 / 0.2 of total accessible fraction {p0.total_fraction:.12g}; both branches use k0={base_lam:.6e} s-1.",
        "",
        "## Gates",
        "",
        "| Gate | Passed |",
        "|---|---:|",
    ]
    for name, value in gates.items():
        lines.append(f"| {name} | {bool(value)} |")
    lines.extend(
        [
            "",
            "## P0 vs P1 cycle 201",
            "",
            "| Quantity | Value |",
            "|---|---:|",
            f"| max phase duration diff (s) | {consistency['max_duration_abs_diff_s']:.3e} |",
            f"| max phase capacity diff (mAh) | {consistency['max_dq_abs_diff_mah']:.3e} |",
            f"| max end voltage diff (V) | {consistency['max_voltage_abs_diff_v']:.3e} |",
            f"| cycle discharge capacity diff (mAh) | {consistency['cycle_capacity_abs_diff_mah']:.3e} |",
            f"| max branch current share error | {consistency['current_share_max_abs_error']:.3e} |",
            f"| total Li diff (mol) | {consistency['total_lithium_abs_diff_mol']:.3e} |",
            f"| electrolyte Li diff (mol) | {consistency['total_electrolyte_lithium_abs_diff_mol']:.3e} |",
            f"| pore volume diff (m3) | {consistency['pore_volume_abs_diff_m3']:.3e} |",
            f"| branch A vs P0 state max abs diff | {state_diffs['branch_a_vs_p0_max_abs']:.3e} |",
            f"| branch B vs P0 state max abs diff | {state_diffs['branch_b_vs_p0_max_abs']:.3e} |",
            f"| branch A vs branch B state max abs diff | {state_diffs['branch_a_vs_branch_b_max_abs']:.3e} |",
            f"| rest duration diff (s) | {rest_comparison['duration_abs_diff_s']:.3e} |",
            f"| rest dq diff (mAh) | {abs(rest_comparison['p0_dq_mah'] - rest_comparison['p1_dq_mah']):.3e} |",
            f"| reload state max abs diff (P0/P1) | {reload_report['p0_state_max_abs_diff']:.3e} / {reload_report['p1_state_max_abs_diff']:.3e} |",
            "",
        ]
    )
    if archive_report is not None:
        lines.extend(
            [
                "## P0 vs archived official cell55 cycle 201",
                "",
                f"- archive: `{archive_report['archive_path']}`",
                f"- max duration diff: `{archive_report['max_duration_abs_diff_s']:.3e} s`; max dq diff: `{archive_report['max_dq_abs_diff_mah']:.3e} mAh`.",
                "",
            ]
        )
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def checkpoint_path_hint(checkpoint: Any) -> str:
    metadata = getattr(checkpoint, "metadata", None)
    if isinstance(metadata, Mapping):
        for key in ("source_path", "path", "checkpoint_path"):
            if key in metadata:
                return str(metadata[key])
    return "checkpoint"


def run_ablation_experiment(
    *,
    checkpoint: Any,
    checkpoint_path: Path,
    protocol_history: str,
    comps: Mapping[str, Any],
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    cycles: int,
    start_cycle: int = 201,
    protocol_code: str = "M",
    arms: Sequence[ArmSpec],
    uniform_match_lam_scales: Sequence[float] = (),
) -> dict[str, Any]:
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    output_dir.mkdir(parents=True, exist_ok=False)
    arm_records = []
    phase_csv_rows = []
    for arm in list(arms) + [
        ArmSpec(f"uniform_match_scale_{scale:.6g}", [1.0], [base_lam * scale])
        for scale in uniform_match_lam_scales
    ]:
        arm_started = time.perf_counter()
        runner = TwinExperiment(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=arm,
            comps=comps,
            data_root=data_root,
            repo_root=repo_root,
        )
        cycle_records = []
        for cycle in range(start_cycle, start_cycle + cycles):
            record = runner.run_cycle(cycle, protocol_code)
            cycle_records.append(
                {
                    "cycle_number": cycle,
                    "discharge_capacity_mah": record["discharge_capacity_mah"],
                    "charge_capacity_mah": record["charge_capacity_mah"],
                    "wall_time_s": record["wall_time_s"],
                    "end_diagnostics": record["end_diagnostics"],
                }
            )
            for phase in record["phases"]:
                diag = phase["diagnostics"]
                branch_rows = []
                for b in diag["branches"]:
                    variables = b["variables"]
                    branch_rows.append(
                        {
                            "branch": b["name"],
                            "fraction": b["fraction"],
                            "weight": b["weight"],
                            "current_a": b["current_a"],
                            "voltage_v": b["voltage_v"],
                            "current_share": b["current_share"],
                            "active_material_mean": variables.get(
                                "Negative electrode active material volume fraction", {}
                            ).get("mean"),
                            "active_material_min": variables.get(
                                "Negative electrode active material volume fraction", {}
                            ).get("min"),
                            "lam_loss_mol": variables.get(
                                "Loss of lithium due to loss of active material in negative electrode [mol]",
                                {},
                            ).get("mean"),
                            "plating_loss_mol": variables.get(
                                "Loss of lithium to negative lithium plating [mol]", {}
                            ).get("mean"),
                            "sei_loss_mol": variables.get(
                                "Loss of lithium to negative SEI [mol]", {}
                            ).get("mean"),
                            "dead_li_conc_mean": variables.get(
                                "Negative dead lithium concentration [mol.m-3]", {}
                            ).get("mean"),
                            "plating_conc_mean": variables.get(
                                "Negative lithium plating concentration [mol.m-3]", {}
                            ).get("mean"),
                            "plating_overpotential_mean": variables.get(
                                "X-averaged negative electrode lithium plating reaction overpotential [V]",
                                {},
                            ).get("mean"),
                            "plating_overpotential_min": variables.get(
                                "X-averaged negative electrode lithium plating reaction overpotential [V]",
                                {},
                            ).get("min"),
                            "neg_potential_mean": variables.get(
                                "X-averaged negative electrode potential [V]", {}
                            ).get("mean"),
                            "neg_potential_min": variables.get(
                                "X-averaged negative electrode potential [V]", {}
                            ).get("min"),
                            "neg_porosity_mean": variables.get(
                                "Negative electrode porosity", {}
                            ).get("mean"),
                            "neg_interfacial_current_mean": variables.get(
                                "X-averaged negative electrode interfacial current density [A.m-2]",
                                {},
                            ).get("mean"),
                            "total_lithium_mol": variables.get(
                                "Total lithium [mol]", {}
                            ).get("mean"),
                            "total_lithium_lost_mol": variables.get(
                                "Total lithium lost [mol]", {}
                            ).get("mean"),
                            "electrolyte_lithium_mol": variables.get(
                                "Total lithium in electrolyte [mol]", {}
                            ).get("mean"),
                        }
                    )
                phase_csv_rows.append(
                    {
                        "arm": arm.name,
                        "cycle": phase["cycle_number"],
                        "phase": phase["phase"],
                        "mode": phase["mode"],
                        "direction": phase["direction"],
                        "duration_s": phase["duration_s"],
                        "dq_mah": phase["dq_mah"],
                        "wall_time_s": phase["wall_time_s"],
                        "total_current_a": diag["total_current_a"],
                        "total_lithium_mol": diag["total_lithium_mol"],
                        "total_lithium_lost_mol": diag["total_lithium_lost_mol"],
                        "total_electrolyte_lithium_mol": diag["total_electrolyte_lithium_mol"],
                        "accessible_pore_volume_m3": diag["accessible_pore_volume_m3"],
                        **{
                            f"b{b_index}_{key}": value
                            for b_index, branch_row in enumerate(branch_rows)
                            for key, value in branch_row.items()
                            if key not in ("branch",)
                        },
                    }
                )
        arm_record = arm.record(base_lam)
        arm_record.update(
            {
                "cycles": cycle_records,
                "wall_time_s": float(time.perf_counter() - arm_started),
                "initial_diagnostics": runner.initial_diagnostics,
                "phase_records": runner.phase_records,
                "final_diagnostics": runner.diagnostics(),
            }
        )
        arm_records.append(arm_record)
    # Write compact CSVs and full JSON.
    if phase_csv_rows:
        fieldnames = list(phase_csv_rows[0].keys())
        for row in phase_csv_rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
        csv_path = output_dir / "phase_diagnostics.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            import csv
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in phase_csv_rows:
                writer.writerow(row)
    payload = {
        "schema_version": 1,
        "experiment": "issue37_local_lam_paired_ablation",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "completed",
        "checkpoint": str(checkpoint_path),
        "protocol_history": protocol_history,
        "protocol_code": protocol_code,
        "cell_id": int(comps["cell_id"]),
        "rpt_cycle": int(comps["rpt_cycle"]),
        "start_cycle": start_cycle,
        "cycle_count": cycles,
        "base_lam_value": base_lam,
        "arms": arm_records,
        "phase_diagnostics_csv": str(output_dir / "phase_diagnostics.csv"),
    }
    _write_json(output_dir / "ablation_report.json", payload)
    lines = [
        "# Issue #37 local LAM twin-branch ablation",
        "",
        f"- Cell {comps['cell_id']}, RPT{comps['rpt_cycle']}, protocol {protocol_history} stage {start_cycle}..{start_cycle + cycles - 1} ({protocol_code}).",
        f"- Base k0 = {base_lam:.6e} s-1 (log10 {math.log10(base_lam):.4f}).",
        "",
        "## Arms",
        "",
        "| Arm | Weights | k/k0 | log10 k | Area-weighted k/k0 | First/last 1C capacity (mAh) | Wall (s) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for arm_record in arm_records:
        caps = [c["discharge_capacity_mah"] for c in arm_record["cycles"]]
        lines.append(
            f"| {arm_record['name']} | {arm_record['weights']} | "
            f"{[round(v, 4) for v in arm_record['lam_ratio_to_base']]} | "
            f"{[round(v, 3) for v in arm_record['lam_log10']]} | "
            f"{arm_record['area_weighted_mean_lam'] / base_lam:.4f} | "
            f"{caps[0]:.3f} / {caps[-1]:.3f} | {arm_record['wall_time_s']:.1f} |"
        )
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
