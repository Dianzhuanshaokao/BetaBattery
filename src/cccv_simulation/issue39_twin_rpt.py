"""Continuous-history twin runner with nominal RPT steps for Issue #39 reference baselines.

Builds on Issue #37 OfficialTwinExperiment and reuses the registered nominal RPT
batch plan; runs cycles and full nominal two-mode RPTs with the same coupled
two-branch solver, boundary wetting/dryout update and EC/Li ledgers.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from cccv_simulation.issue37_twin import unpack_branch_states
from cccv_simulation.issue39_clean_gate import validate_clean_dev51_checkpoint
from cccv_simulation.issue39_history import (
    build_checkpoint_identity,
    load_continuous_runner_state,
    save_continuous_runner_state,
)
from cccv_simulation.issue39_runner import _compact_history_row, _write_json_atomic_new
from cccv_simulation.issue39_twin import (
    build_pairing_config,
    pairing_arm_specs,
    write_diagnostic_bundle,
)


class TwinRPTContractError(ValueError):
    """Raised when a continuous twin protocol request violates the contract."""


# The coupled two-branch DAE has algebraic branch-current variables whose values
# are near zero during zero-current RPT rests.  With the nominal single-branch
# atol=1e-12 the IDA Newton correction test on these coupling currents can fail
# (flag -4) even when the algebraic residual is ~5e-13; a 1e-10 A absolute
# tolerance (3e-11 of the 3.5 Ah nominal current) restores exact zero-current
# rest convergence without changing the physical rest current.  Applied only to
# Issue #39 continuous twin RPT runs; the default Issue #37 solver is unchanged.
BRANCH_CURRENT_ATOL_A = 1e-10


def _phase_kwargs_for_rpt_step(spec: Mapping[str, Any]) -> dict[str, Any]:
    control = str(spec.get("control"))
    direction = str(spec.get("direction", "rest"))
    if control == "REST":
        duration = float(spec["duration_s"])
        return {
            "mode": "CC",
            "direction": "charge",
            "p_values": (0.0, 10.0),
            "max_duration_s": duration,
            "event_expected": False,
            "t_eval": np.array([0.0, duration]),
        }
    if control == "CC":
        current = (-1.0 if direction == "charge" else 1.0) * float(spec["c_rate"]) * 3.5
        termination = str(spec.get("termination_kind"))
        if termination == "duration":
            duration = float(spec["duration_s"])
            cutoff = 2.5 if direction == "discharge" else 4.2
            return {
                "mode": "CC",
                "direction": direction,
                "p_values": (current, cutoff),
                "max_duration_s": duration,
                "event_expected": False,
                "t_eval": np.array([0.0, duration]),
            }
        return {
            "mode": "CC",
            "direction": direction,
            "p_values": (current, float(spec["until_voltage_v"])),
            "max_duration_s": 48 * 3600.0,
            "event_expected": True,
            "t_eval": np.array([0.0, 48 * 3600.0]),
        }
    if control == "CV":
        return {
            "mode": "CV",
            "direction": direction,
            "p_values": (
                float(spec["voltage_v"]),
                float(spec["until_current_c_rate"]) * 3.5,
            ),
            "max_duration_s": 48 * 3600.0,
            "event_expected": True,
            "t_eval": np.array([0.0, 48 * 3600.0]),
        }
    raise TwinRPTContractError(f"unsupported RPT step control: {control}")


class OfficialTwinRPTExperiment:
    """Lazy proxy to OfficialTwinExperiment with an additional ``run_rpt`` method."""

    @staticmethod
    def create(**kwargs: Any) -> Any:
        from cccv_simulation.issue37_official_twin import OfficialTwinExperiment
        from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan, cycle_step_list

        base_class = OfficialTwinExperiment
        phase_chunk_duration_s = kwargs.pop("phase_chunk_duration_s", None)

        class _TwinRPT(base_class):
            def __init__(self, *args: Any, **inner_kwargs: Any) -> None:
                super().__init__(*args, **inner_kwargs)
                self.phase_chunk_duration_s = (
                    None if phase_chunk_duration_s is None else float(phase_chunk_duration_s)
                )
                self.phase_min_chunk_duration_s = 10.0
                if self.phase_chunk_duration_s is not None and (
                    not math.isfinite(self.phase_chunk_duration_s)
                    or self.phase_chunk_duration_s <= 0.0
                ):
                    raise TwinRPTContractError("phase_chunk_duration_s must be positive finite")

            def _run_generic_phase(self, **phase_kwargs: Any) -> dict[str, Any]:
                # Only event-driven phases are split; fixed-duration rest/pulse
                # phases retain their original single-solve behavior.
                if (
                    self.phase_chunk_duration_s is None
                    or not bool(phase_kwargs.get("event_expected", False))
                    or float(phase_kwargs.get("max_duration_s", 0.0)) <= self.phase_chunk_duration_s
                ):
                    return super()._run_generic_phase(**phase_kwargs)
                phase_label = str(phase_kwargs["phase_label"])
                mode = str(phase_kwargs["mode"])
                direction = str(phase_kwargs["direction"])
                p_values = phase_kwargs["p_values"]
                max_duration_s = float(phase_kwargs["max_duration_s"])
                metadata = phase_kwargs.get("metadata")
                start_index = len(self.phase_records)
                q_start = float(self.X[-1])
                wall_started = time.perf_counter()
                total_duration = 0.0
                remaining = max_duration_s
                event_completed = False
                final_event_values = None
                chunk_index = 0
                current_chunk_duration = float(self.phase_chunk_duration_s)
                fallback_events: list[dict[str, Any]] = []
                while remaining > 1e-9:
                    duration = min(current_chunk_duration, remaining)
                    chunk_kwargs = dict(phase_kwargs)
                    chunk_kwargs.update(
                        {
                            "phase_label": f"{phase_label}_chunk{chunk_index}",
                            "max_duration_s": duration,
                            "event_expected": False,
                            "t_eval": np.array([0.0, duration]),
                        }
                    )
                    try:
                        chunk_record = super()._run_generic_phase(**chunk_kwargs)
                    except RuntimeError as exc:
                        if duration <= self.phase_min_chunk_duration_s + 1e-12:
                            raise RuntimeError(
                                f"{phase_label} adaptive chunk solve failed at minimum chunk "
                                f"{duration:g}s: {exc}"
                            ) from exc
                        fallback_events.append(
                            {
                                "failed_chunk_duration_s": float(duration),
                                "remaining_s": float(remaining),
                                "error": str(exc),
                            }
                        )
                        current_chunk_duration = max(
                            self.phase_min_chunk_duration_s, duration / 2.0
                        )
                        continue
                    total_duration += float(chunk_record["duration_s"])
                    final_event_values = chunk_record.get("final_event_values")
                    chunk_index += 1
                    if chunk_record.get("event_completed"):
                        event_completed = True
                        break
                    remaining -= float(chunk_record["duration_s"])
                    if chunk_record["duration_s"] <= 0.0:
                        break
                chunk_records = self.phase_records[start_index:]
                del self.phase_records[start_index:]
                if not event_completed:
                    raise RuntimeError(f"{phase_label} did not complete its registered event")
                wall = time.perf_counter() - wall_started
                combined = {
                    "phase": phase_label,
                    "mode": mode,
                    "direction": direction,
                    "p_values": [float(v) for v in p_values],
                    "status": "completed",
                    "termination": "event",
                    "event_completed": True,
                    "duration_s": float(total_duration),
                    "wall_time_s": float(wall),
                    "outer_wall_time_s": float(wall),
                    "dq_mah": float((float(self.X[-1]) - q_start) * 1000.0),
                    "final_event_values": final_event_values,
                    "fractions": list(self.current_fractions),
                    "diagnostics": self.diagnostics(),
                    "chunk_count": len(chunk_records),
                    "chunk_duration_s": self.phase_chunk_duration_s,
                    "final_chunk_duration_s": float(current_chunk_duration),
                    "adaptive_fallback_events": fallback_events,
                }
                if metadata:
                    combined.update(metadata)
                self.phase_records.append(combined)
                return combined
            def run_rpt(self, rpt_cycle: int, reference: Mapping[str, Any], protocol_history: str) -> dict[str, Any]:
                plan = nominal_rpt_batch_plan(int(rpt_cycle), reference, anchor_at_0p1c_discharge=False)
                if sorted(plan.get("selected_mode_rates", [])) != [0.1, 0.5]:
                    raise TwinRPTContractError("only complete two-mode nominal RPT is supported")
                batches = []
                total_discharge_mah = 0.0
                total_charge_mah = 0.0
                for batch in plan["batches"]:
                    start_states, _, _ = unpack_branch_states(
                        np.concatenate([self.X, self.Z]), n_branches=self.n_branches
                    )
                    start_states = [state.copy() for state in start_states]
                    self._cycle_state_samples = [[state.copy() for state in start_states]]
                    phases = []
                    discharge_mah = 0.0
                    charge_mah = 0.0
                    batch_index = int(batch["batch_index"])
                    batch_started = time.perf_counter()
                    for spec in batch["steps"]:
                        phase_args = _phase_kwargs_for_rpt_step(spec)
                        record = self._run_generic_phase(
                            phase_label=str(spec["phase"]),
                            mode=phase_args["mode"],
                            direction=phase_args["direction"],
                            p_values=phase_args["p_values"],
                            max_duration_s=float(phase_args["max_duration_s"]),
                            event_expected=bool(phase_args["event_expected"]),
                            t_eval=phase_args["t_eval"],
                            metadata={
                                "rpt_cycle": int(rpt_cycle),
                                "batch_index": batch_index,
                                "batch_kind": batch.get("kind"),
                                "batch_mode_c_rate": batch.get("mode_c_rate"),
                                "protocol_history": protocol_history,
                            },
                        )
                        if str(spec.get("direction")) == "discharge":
                            discharge_mah += float(record["dq_mah"])
                        elif str(spec.get("direction")) == "charge":
                            charge_mah += -float(record["dq_mah"])
                        phases.append(record)
                    batch_duration = float(sum(float(p["duration_s"]) for p in phases))
                    boundary_summary = self._advance_boundaries(
                        cycle_number=int(rpt_cycle) * 1000 + batch_index,
                        start_branch_states=start_states,
                        cycle_duration_s=batch_duration,
                    )
                    boundary_summary = dict(boundary_summary)
                    boundary_summary.update(
                        {
                            "rpt_cycle": int(rpt_cycle),
                            "batch_index": batch_index,
                            "batch_kind": batch.get("kind"),
                            "batch_mode_c_rate": batch.get("mode_c_rate"),
                        }
                    )
                    self.cumulative_discharge_ah += discharge_mah / 1000.0
                    total_discharge_mah += discharge_mah
                    total_charge_mah += charge_mah
                    batches.append(
                        {
                            "rpt_cycle": int(rpt_cycle),
                            "batch_index": batch_index,
                            "kind": batch.get("kind"),
                            "mode_c_rate": batch.get("mode_c_rate"),
                            "soc_index": batch.get("soc_index"),
                            "nominal_soc_target_pct": batch.get("nominal_soc_target_pct"),
                            "batch_discharge_mah": float(discharge_mah),
                            "batch_charge_mah": float(charge_mah),
                            "batch_duration_s": batch_duration,
                            "wall_time_s": float(time.perf_counter() - batch_started),
                            "features": [
                                {
                                    "phase": p["phase"],
                                    "direction": p["direction"],
                                    "duration_s": p["duration_s"],
                                    "dq_mah": p["dq_mah"],
                                    "event_completed": p["event_completed"],
                                    "termination": p["termination"],
                                }
                                for p in phases
                            ],
                            "boundary_update": boundary_summary,
                            "end_diagnostics": self.diagnostics(),
                        }
                    )
                return {
                    "rpt_cycle": int(rpt_cycle),
                    "status": "completed",
                    "full_rpt_protocol_complete": True,
                    "batch_count": len(batches),
                    "total_discharge_mah": float(total_discharge_mah),
                    "total_charge_mah": float(total_charge_mah),
                    "batches": batches,
                }

        return _TwinRPT(**kwargs)


def default_stage_schedule(
    protocol_history: str,
    *,
    start_index: int = 1,
    end_cycle: int = 339,
) -> list[dict[str, Any]]:
    """Build real nominal schedule after an RPT100 baseline checkpoint.

    E.g. DDHHH from RPT100: cycles101-200 D, RPT200, cycles201-300 H,
    RPT300, cycles301-339 H.
    """

    if len(protocol_history) != 5 or any(ch not in "MDH" for ch in protocol_history):
        raise TwinRPTContractError("protocol_history must be a registered 5-letter M/D/H code")
    if end_cycle <= 100 * start_index or end_cycle > 500:
        raise TwinRPTContractError("end_cycle outside 101..500")
    stages: list[dict[str, Any]] = []
    for index in range(start_index, min(5, (end_cycle - 1) // 100 + 1)):
        cycle_start = 100 * index + 1
        cycle_end = min(end_cycle, 100 * (index + 1))
        if cycle_start <= cycle_end:
            stages.append(
                {
                    "type": "cycles",
                    "protocol_code": protocol_history[index],
                    "start_cycle": cycle_start,
                    "end_cycle": cycle_end,
                }
            )
        if index < 4 and cycle_end == 100 * (index + 1) and cycle_end < end_cycle:
            stages.append({"type": "rpt", "rpt_cycle": cycle_end})
    return stages


def run_issue39_continuous_pairing(
    *,
    checkpoint_path: Path,
    results_root: Path,
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    protocol_history: str,
    end_cycle: int = 339,
    f: float = 0.2,
    lambdas: Sequence[float] = (1.0, 3.0),
    t2_ratio: float = 4.0,
    u3_recal_lam_ratio: float | None = None,
    clean_manifest_path: Path | None = None,
    lineage_tier: str = "synthetic_reference_mechanism",
    save_state_every_cycle: bool = True,
    stop_on_cycle_error: bool = True,
    only_arms: Sequence[str] | None = None,
    runner_factory: Any | None = None,
) -> dict[str, Any]:
    from data_processing.mj1_raw_qv import load_rpt_reference_voltages, build_custom_rpt_reference_proxy

    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    gate = validate_clean_dev51_checkpoint(
        checkpoint_path,
        clean_manifest_path=Path(clean_manifest_path) if clean_manifest_path is not None else None,
        results_root=results_root,
        project_root=repo_root,
        lineage_tier=lineage_tier,
        expected_protocol_history=protocol_history,
    )
    checkpoint_path = Path(gate["checkpoint_path"])
    output_dir.mkdir(parents=True)
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=gate["cell_id"],
        rpt_cycle=gate["rpt_cycle"],
        protocol_history=gate["protocol_history"],
        clean_lineage_verified=gate["clean_lineage_verified"],
        clean_manifest_path=Path(clean_manifest_path) if clean_manifest_path is not None else None,
        lineage_tier=gate.get("lineage_tier", lineage_tier),
        lineage_label=gate.get("lineage_label"),
    )
    if runner_factory is None:
        from cccv_simulation.endpoint_state import load_endpoint_checkpoint
        from cccv_simulation.issue37_experiments import build_shared_components
        from cccv_simulation.issue37_twin import LAM_PARAMETER

        checkpoint = load_endpoint_checkpoint(checkpoint_path)
        comps = build_shared_components(
            checkpoint,
            protocol_history=protocol_history,
            data_root=Path(data_root),
            repo_root=Path(repo_root),
        )
        base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
        comps = dict(comps)
        solver_cfg = dict(comps["solver_cfg"])
        solver_cfg["branch_current_atol_a"] = BRANCH_CURRENT_ATOL_A
        comps["solver_cfg"] = solver_cfg

        def _default_factory(**kwargs: Any) -> Any:
            return OfficialTwinRPTExperiment.create(**kwargs, comps=comps)
    else:
        checkpoint = None
        comps = None
        raise TwinRPTContractError("explicit runner_factory requires base_lam handling not available here")
    config = build_pairing_config(
        base_lam,
        f=f,
        lambdas=lambdas,
        t2_ratio=t2_ratio,
        u3_recal_lam_ratio=u3_recal_lam_ratio,
    )
    arms = pairing_arm_specs(config)
    if only_arms:
        allowed = {str(name) for name in only_arms}
        arms = [arm for arm in arms if str(arm.name) in allowed]
        missing = sorted(allowed - {str(arm.name) for arm in arms})
        if missing:
            raise TwinRPTContractError(f"requested arms unavailable: {missing}")
    try:
        reference = load_rpt_reference_voltages(
            int(gate["cell_id"]), protocol_history, data_root=Path(data_root)
        )
    except FileNotFoundError:
        reference = build_custom_rpt_reference_proxy(
            cell_id=int(gate["cell_id"]), protocol_code=protocol_history, data_root=Path(data_root)
        )
    stages = default_stage_schedule(protocol_history, start_index=1, end_cycle=int(end_cycle))
    from cccv_simulation.issue37_experiments import _jsonable

    arm_records = []
    rpt_all_rows = []
    state_dir = output_dir / "states"
    for arm in arms:
        runner = _default_factory(
            checkpoint=checkpoint,
            protocol_history=protocol_history,
            arm=arm,
            data_root=Path(data_root),
            repo_root=Path(repo_root),
        )
        arm_name = str(arm.name)
        cycles_records = []
        rpt_records = []
        history_rows = []
        arm_started = time.perf_counter()
        for stage in stages:
            if stage["type"] == "cycles":
                for cycle in range(int(stage["start_cycle"]), int(stage["end_cycle"]) + 1):
                    record = runner.run_cycle(cycle, str(stage["protocol_code"]))
                    cycle_record = {
                        "cycle_number": int(cycle),
                        "discharge_capacity_mah": float(record["discharge_capacity_mah"]),
                        "charge_capacity_mah": float(record.get("charge_capacity_mah", float("nan"))),
                        "wall_time_s": float(record.get("wall_time_s", 0.0)),
                        "boundary_update": record.get("boundary_update"),
                        "end_diagnostics": record.get("end_diagnostics"),
                    }
                    cycles_records.append(cycle_record)
                    history_rows.append(_compact_history_row(record, runner))
                    if save_state_every_cycle:
                        snapshot = state_dir / arm_name / f"cycle_{cycle:04d}.npz"
                        save_continuous_runner_state(
                            runner,
                            snapshot,
                            checkpoint_identity=identity,
                            history_rows=history_rows,
                            last_cycle=cycle,
                            next_cycle=cycle + 1,
                        )
            else:
                rpt_cycle = int(stage["rpt_cycle"])
                rpt_record = runner.run_rpt(rpt_cycle, reference, protocol_history)
                rpt_records.append(rpt_record)
                for batch in rpt_record["batches"]:
                    rpt_all_rows.append(
                        {
                            "arm": arm_name,
                            "rpt_cycle": rpt_cycle,
                            "batch_index": batch["batch_index"],
                            "kind": batch["kind"],
                            "mode_c_rate": batch["mode_c_rate"],
                            "batch_discharge_mah": batch["batch_discharge_mah"],
                            "batch_charge_mah": batch["batch_charge_mah"],
                            "batch_duration_s": batch["batch_duration_s"],
                            "max_abs_share_minus_weight": (
                                max(
                                    [
                                        abs(float(b["current_share"]) - float(w))
                                        for b, w in zip(
                                            batch["end_diagnostics"]["branches"],
                                            arm.weights,
                                        )
                                        if b.get("current_share") is not None
                                    ],
                                    default=None,
                                )
                            ),
                        }
                    )
        arm_records.append(
            {
                "name": arm_name,
                "weights": list(getattr(arm, "weights")),
                "lam_values": list(getattr(arm, "lam_values")),
                "initial_diagnostics": getattr(runner, "initial_diagnostics", {}),
                "cycles": cycles_records,
                "rpt_records": rpt_records,
                "wall_time_s": float(time.perf_counter() - arm_started),
            }
        )
    import csv

    rpt_csv = output_dir / "rpt_batch_summary.csv"
    if rpt_all_rows:
        with rpt_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rpt_all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rpt_all_rows)
    report_payload = {"arms": arm_records}
    diagnostics = write_diagnostic_bundle(report_payload, output_dir / "diagnostics", config=config)
    summary = {
        "schema_version": 1,
        "experiment": "issue39_continuous_reference_twin_pairing",
        "checkpoint_attestation": gate,
        "lineage_tier": gate.get("lineage_tier", lineage_tier),
        "lineage_label": gate.get("lineage_label"),
        "formal_calibration_allowed": gate.get("formal_calibration_allowed", False),
        "protocol_history": protocol_history,
        "end_cycle": int(end_cycle),
        "stages": stages,
        "pairing_config": config,
        "solver_numerics": {
            "branch_current_atol_a": BRANCH_CURRENT_ATOL_A,
            "physical_rest_current_a": 0.0,
            "reason": "two-branch coupling current absolute tolerance for zero-current RPT rest convergence",
        },
        "diagnostics": diagnostics,
        "rpt_batch_summary_csv": str(rpt_csv) if rpt_all_rows else None,
        "arms": [
            {
                "name": a["name"],
                "weights": a["weights"],
                "lam_values": a["lam_values"],
                "cycle_count": len(a["cycles"]),
                "rpt_cycles": [r["rpt_cycle"] for r in a["rpt_records"]],
                "wall_time_s": a["wall_time_s"],
            }
            for a in arm_records
        ],
    }
    _write_json_atomic_new(output_dir / "run_summary.json", summary)
    (output_dir / "full_report.json").write_text(
        json.dumps(_jsonable(report_payload), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def continuation_stages(
    protocol_history: str,
    *,
    last_cycle: int,
    end_cycle: int,
) -> list[dict[str, Any]]:
    """Return remaining real protocol stages after a saved state at ``last_cycle``.

    The saved state is interpreted as the state immediately after ``last_cycle``
    completed but before any RPT whose boundary is that same cycle (as stored by
    the continuous runner).  Thus an RPT at ``rpt_cycle >= last_cycle`` remains
    pending, while cycle stages start at ``last_cycle + 1``.  This reproduces
    the original stage order, e.g. last_cycle=200 -> RPT200 then cycle201;
    last_cycle=339 -> cycles340-400, RPT400, cycles401-458.
    """

    last_cycle = int(last_cycle)
    end_cycle = int(end_cycle)
    if end_cycle <= last_cycle:
        raise TwinRPTContractError("end_cycle must be greater than last_cycle")
    if last_cycle < 100 or last_cycle > 500:
        raise TwinRPTContractError("last_cycle must lie in 100..500")
    full = default_stage_schedule(protocol_history, start_index=1, end_cycle=end_cycle)
    stages: list[dict[str, Any]] = []
    next_cycle = last_cycle + 1
    for stage in full:
        if stage["type"] == "cycles":
            start = max(int(stage["start_cycle"]), next_cycle)
            end = min(int(stage["end_cycle"]), end_cycle)
            if start <= end:
                stages.append(
                    {
                        "type": "cycles",
                        "protocol_code": stage["protocol_code"],
                        "start_cycle": int(start),
                        "end_cycle": int(end),
                    }
                )
        else:
            rpt_cycle = int(stage["rpt_cycle"])
            if last_cycle <= rpt_cycle <= end_cycle:
                stages.append({"type": "rpt", "rpt_cycle": int(rpt_cycle)})
    if not any(stage["type"] == "cycles" for stage in stages):
        raise TwinRPTContractError("continuation schedule has no cycle stages")
    return stages


def _rpt_conservation_summary(rpt_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    max_li = 0.0
    max_ec = 0.0
    max_pore = 0.0
    all_audits = True
    batches = 0
    for rpt in rpt_records:
        for batch in rpt.get("batches", []) or []:
            batches += 1
            update = batch.get("boundary_update") or {}
            branches = update.get("branches") or []
            if "whole_cell_lithium_residual_sum_mol" in update:
                max_li = max(max_li, abs(float(update["whole_cell_lithium_residual_sum_mol"])))
            for branch in branches:
                diagnostics = branch.get("external_diagnostics") or {}
                max_ec = max(max_ec, abs(float(diagnostics.get("reaction_ec_balance_residual_mol", 0.0))))
                max_pore = max(
                    max_pore,
                    abs(float(diagnostics.get("physical_pore_volume_conservation_residual_m3", 0.0))),
                )
                if not bool((branch.get("audit") or {}).get("passed", False)):
                    all_audits = False
                if "whole_cell_lithium_balance_residual_mol" in branch:
                    max_li = max(max_li, abs(float(branch["whole_cell_lithium_balance_residual_mol"])))
    return {
        "batches_checked": int(batches),
        "max_whole_cell_lithium_residual_mol": float(max_li),
        "max_reaction_ec_balance_residual_mol": float(max_ec),
        "max_physical_pore_conservation_residual_m3": float(max_pore),
        "all_branch_audits_passed": bool(all_audits),
    }


def run_issue39_continuation_single_arm(
    *,
    checkpoint_path: Path,
    results_root: Path,
    data_root: Path,
    repo_root: Path,
    output_dir: Path,
    protocol_history: str,
    arm_label: str,
    resume_state_path: Path,
    end_cycle: int,
    f: float = 0.2,
    lambdas: Sequence[float] = (1.0, 3.0),
    t2_ratio: float = 4.0,
    u3_recal_lam_ratio: float | None = None,
    clean_manifest_path: Path | None = None,
    lineage_tier: str = "historical_mechanism",
    save_state_every_cycle: bool = True,
    phase_chunk_duration_s: float | None = None,
) -> dict[str, Any]:
    """Continue one twin pairing arm from a saved continuous-history state.

    The original run directory and its snapshots are never written.  Identity,
    arm parameters, cycle continuity, model time, cumulative discharge and
    current fractions are validated before continuing; new snapshots, reports
    and diagnostics are written to a fresh output directory.
    """

    from data_processing.mj1_raw_qv import load_rpt_reference_voltages, build_custom_rpt_reference_proxy
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint
    from cccv_simulation.issue37_experiments import _jsonable, build_shared_components
    from cccv_simulation.issue37_twin import LAM_PARAMETER

    output_dir = Path(output_dir)
    resume_state_path = Path(resume_state_path)
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite output directory: {output_dir}")
    if not resume_state_path.is_file() or not resume_state_path.with_suffix(".history.json").is_file():
        raise TwinRPTContractError(f"resume state or history file missing: {resume_state_path}")
    gate = validate_clean_dev51_checkpoint(
        checkpoint_path,
        clean_manifest_path=Path(clean_manifest_path) if clean_manifest_path is not None else None,
        results_root=results_root,
        project_root=repo_root,
        lineage_tier=lineage_tier,
        expected_protocol_history=protocol_history,
    )
    checkpoint_path = Path(gate["checkpoint_path"])
    identity = build_checkpoint_identity(
        checkpoint_path,
        cell_id=gate["cell_id"],
        rpt_cycle=gate["rpt_cycle"],
        protocol_history=gate["protocol_history"],
        clean_lineage_verified=gate["clean_lineage_verified"],
        clean_manifest_path=Path(clean_manifest_path) if clean_manifest_path is not None else None,
        lineage_tier=gate.get("lineage_tier", lineage_tier),
        lineage_label=gate.get("lineage_label"),
    )
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    comps = build_shared_components(
        checkpoint,
        protocol_history=protocol_history,
        data_root=Path(data_root),
        repo_root=Path(repo_root),
    )
    base_lam = float(comps["candidate"].parameter_values[LAM_PARAMETER])
    comps = dict(comps)
    solver_cfg = dict(comps["solver_cfg"])
    solver_cfg["branch_current_atol_a"] = BRANCH_CURRENT_ATOL_A
    comps["solver_cfg"] = solver_cfg
    config = build_pairing_config(
        base_lam,
        f=f,
        lambdas=lambdas,
        t2_ratio=t2_ratio,
        u3_recal_lam_ratio=u3_recal_lam_ratio,
    )
    arms = pairing_arm_specs(config)
    matches = [arm for arm in arms if str(arm.name) == str(arm_label)]
    if len(matches) != 1:
        raise TwinRPTContractError(f"requested arm not found uniquely: {arm_label!r}")
    arm = matches[0]
    arm_name = str(arm.name)
    try:
        reference = load_rpt_reference_voltages(
            int(gate["cell_id"]), protocol_history, data_root=Path(data_root)
        )
    except FileNotFoundError:
        reference = build_custom_rpt_reference_proxy(
            cell_id=int(gate["cell_id"]), protocol_code=protocol_history, data_root=Path(data_root)
        )
    # Read saved cycle before creating output so a bad/mismatched state fails cleanly.
    saved_payload = json.loads(resume_state_path.with_suffix(".history.json").read_text(encoding="utf-8"))
    last_cycle = int(saved_payload["last_cycle"])
    if int(saved_payload["next_cycle"]) != last_cycle + 1:
        raise TwinRPTContractError("saved state next_cycle is not last_cycle+1")
    stages = continuation_stages(protocol_history, last_cycle=last_cycle, end_cycle=int(end_cycle))
    output_dir.mkdir(parents=True)
    state_dir = output_dir / "states" / arm_name
    runner = OfficialTwinRPTExperiment.create(
        checkpoint=checkpoint,
        protocol_history=protocol_history,
        arm=arm,
        comps=comps,
        data_root=Path(data_root),
        repo_root=Path(repo_root),
        phase_chunk_duration_s=phase_chunk_duration_s,
    )
    loaded = load_continuous_runner_state(
        runner,
        resume_state_path,
        expected_checkpoint_identity=identity,
        expected_next_cycle=last_cycle + 1,
    )
    prior_rows = list(loaded["history_payload"].get("history_rows", []))
    if not prior_rows or int(prior_rows[-1]["cycle"]) != last_cycle:
        raise TwinRPTContractError("prior history rows do not align with saved last_cycle")
    history_rows = [dict(row) for row in prior_rows]
    initial_diagnostics = runner.diagnostics()
    cycles_records: list[dict[str, Any]] = []
    rpt_records: list[dict[str, Any]] = []
    rpt_all_rows: list[dict[str, Any]] = []
    arm_started = time.perf_counter()
    last_completed_cycle = last_cycle
    for stage in stages:
        if stage["type"] == "cycles":
            for cycle in range(int(stage["start_cycle"]), int(stage["end_cycle"]) + 1):
                if cycle != last_completed_cycle + 1:
                    raise TwinRPTContractError(
                        f"cycle continuity violation: expected {last_completed_cycle + 1}, got {cycle}"
                    )
                record = runner.run_cycle(cycle, str(stage["protocol_code"]))
                cycle_record = {
                    "cycle_number": int(cycle),
                    "discharge_capacity_mah": float(record["discharge_capacity_mah"]),
                    "charge_capacity_mah": float(record.get("charge_capacity_mah", float("nan"))),
                    "wall_time_s": float(record.get("wall_time_s", 0.0)),
                    "boundary_update": record.get("boundary_update"),
                    "end_diagnostics": record.get("end_diagnostics"),
                }
                cycles_records.append(cycle_record)
                history_rows.append(_compact_history_row(record, runner))
                last_completed_cycle = cycle
                if save_state_every_cycle:
                    snapshot = state_dir / f"cycle_{cycle:04d}.npz"
                    save_continuous_runner_state(
                        runner,
                        snapshot,
                        checkpoint_identity=identity,
                        history_rows=history_rows,
                        last_cycle=cycle,
                        next_cycle=cycle + 1,
                    )
        else:
            rpt_cycle = int(stage["rpt_cycle"])
            rpt_record = runner.run_rpt(rpt_cycle, reference, protocol_history)
            rpt_records.append(rpt_record)
            for batch in rpt_record["batches"]:
                rpt_all_rows.append(
                    {
                        "arm": arm_name,
                        "rpt_cycle": rpt_cycle,
                        "batch_index": batch["batch_index"],
                        "kind": batch["kind"],
                        "mode_c_rate": batch["mode_c_rate"],
                        "batch_discharge_mah": batch["batch_discharge_mah"],
                        "batch_charge_mah": batch["batch_charge_mah"],
                        "batch_duration_s": batch["batch_duration_s"],
                        "max_abs_share_minus_weight": (
                            max(
                                [
                                    abs(float(b["current_share"]) - float(w))
                                    for b, w in zip(
                                        batch["end_diagnostics"]["branches"],
                                        arm.weights,
                                    )
                                    if b.get("current_share") is not None
                                ],
                                default=None,
                            )
                        ),
                    }
                )
    arm_record = {
        "name": arm_name,
        "weights": list(getattr(arm, "weights")),
        "lam_values": list(getattr(arm, "lam_values")),
        "initial_diagnostics": initial_diagnostics,
        "cycles": cycles_records,
        "rpt_records": rpt_records,
        "wall_time_s": float(time.perf_counter() - arm_started),
    }
    import csv

    rpt_csv = output_dir / "rpt_batch_summary.csv"
    if rpt_all_rows:
        with rpt_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rpt_all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(rpt_all_rows)
    report_payload = {"arms": [arm_record]}
    diagnostics = write_diagnostic_bundle(report_payload, output_dir / "diagnostics", config=None)
    rpt_conservation = _rpt_conservation_summary(rpt_records)
    if not rpt_conservation["all_branch_audits_passed"]:
        raise RuntimeError(f"RPT branch audit failed during continuation: {rpt_conservation}")
    if not all(
        bool(item.get("all_branch_audits_passed"))
        for item in (diagnostics.get("conservation") or {}).values()
    ):
        raise RuntimeError(f"cycle branch audit failed during continuation: {diagnostics.get('conservation')}")
    summary = {
        "schema_version": 1,
        "experiment": "issue39_continuation_single_arm",
        "checkpoint_attestation": gate,
        "lineage_tier": gate.get("lineage_tier", lineage_tier),
        "lineage_label": gate.get("lineage_label"),
        "formal_calibration_allowed": gate.get("formal_calibration_allowed", False),
        "protocol_history": protocol_history,
        "pairing_config": config,
        "solver_numerics": {
            "branch_current_atol_a": BRANCH_CURRENT_ATOL_A,
            "physical_rest_current_a": 0.0,
            "reason": "two-branch coupling current absolute tolerance for zero-current RPT rest convergence",
        },
        "continuation": {
            "arm": arm_name,
            "resume_state_path": str(resume_state_path),
            "resume_state_npz_sha256": _sha256_file(resume_state_path),
            "resume_state_history_sha256": _sha256_file(resume_state_path.with_suffix(".history.json")),
            "resume_last_cycle": int(last_cycle),
            "next_cycle": int(last_cycle + 1),
            "end_cycle": int(end_cycle),
            "prior_history_rows": len(prior_rows),
            "new_cycle_rows": len(cycles_records),
            "history_rows_total": len(history_rows),
            "stages": stages,
            "phase_chunk_duration_s": phase_chunk_duration_s,
        },
        "rpt_conservation": rpt_conservation,
        "diagnostics": diagnostics,
        "rpt_batch_summary_csv": str(rpt_csv) if rpt_all_rows else None,
        "arms": [
            {
                "name": arm_name,
                "weights": list(getattr(arm, "weights")),
                "lam_values": list(getattr(arm, "lam_values")),
                "cycle_count": len(cycles_records),
                "first_cycle": int(cycles_records[0]["cycle_number"]) if cycles_records else None,
                "last_cycle": int(cycles_records[-1]["cycle_number"]) if cycles_records else None,
                "rpt_cycles": [int(r["rpt_cycle"]) for r in rpt_records],
                "wall_time_s": arm_record["wall_time_s"],
            }
        ],
    }
    _write_json_atomic_new(output_dir / "run_summary.json", summary)
    (output_dir / "full_report.json").write_text(
        json.dumps(_jsonable(report_payload), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
