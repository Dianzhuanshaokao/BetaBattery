"""Backbone and matched-state counterfactual trajectory execution."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import traceback
from typing import Any, Mapping

import numpy as np
from scipy.stats import qmc

from degradation.eol_backend import PhysicalCycleResult, SolverProfile
from degradation.eol_inventory import EOLTrajectorySpec
from degradation.eol_storage import append_jsonl_locked, load_checkpoint, save_checkpoint, save_trajectory_shard
from lifecycle.contracts import LifecycleAction, LifecycleState


@dataclass(frozen=True)
class TrajectoryRunSummary:
    trajectory_id: int
    status: str
    eol_reached: bool
    cycles_completed: int
    final_soh: float
    branch_count: int
    shard_path: Path


class BranchSimulationError(RuntimeError):
    def __init__(self, threshold: float, branch_spec: EOLTrajectorySpec, cause: Exception):
        super().__init__(f"Counterfactual branch failed at SOH threshold {threshold:g}: {cause}")
        self.threshold = threshold
        self.branch_spec = branch_spec
        self.__cause__ = cause


class BackboneSimulationError(RuntimeError):
    def __init__(self, cycle_index: int, state: LifecycleState, cause: Exception):
        super().__init__(f"Backbone cycle {cycle_index} failed: {cause}")
        self.cycle_index = int(cycle_index)
        self.state = state
        self.__cause__ = cause


def _stable_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _empty_accumulated() -> dict[str, list[Any]]:
    return {
        "states": [],
        "actions": [],
        "contexts": [],
        "next_states": [],
        "diagnostics": [],
        "risks": [],
        "priv_obs": [],
        "trajectory_ids": [],
        "cycle_indices": [],
        "protocol_family": [],
        "sample_kind": [],
        "parent_trajectory_ids": [],
    }


def _protocol_code(protocol_family: str) -> int:
    return 0 if protocol_family == "cccv" else 1


def _append_transition(
    accumulated: dict[str, list[Any]],
    *,
    state: LifecycleState,
    action: LifecycleAction,
    ambient_temperature_k: float,
    result: PhysicalCycleResult,
    trajectory_id: int,
    cycle_index: int,
    protocol_family: str,
    sample_kind: int,
) -> None:
    accumulated["states"].append(state.to_array())
    accumulated["actions"].append(action.to_array())
    accumulated["contexts"].append([float(ambient_temperature_k)])
    accumulated["next_states"].append(result.next_state.to_array())
    accumulated["diagnostics"].append(
        [
            result.diagnostics["charging_time_hours"],
            result.diagnostics["t_max_k"],
            result.diagnostics["v_max_v"],
        ]
    )
    accumulated["risks"].append(
        [result.risks.life_damage, result.risks.plating_risk, result.risks.thermal_risk]
    )
    accumulated["priv_obs"].append(result.privileged_obs.to_array())
    accumulated["trajectory_ids"].append(int(trajectory_id))
    accumulated["cycle_indices"].append(int(cycle_index))
    accumulated["protocol_family"].append(_protocol_code(protocol_family))
    accumulated["sample_kind"].append(int(sample_kind))
    accumulated["parent_trajectory_ids"].append(int(trajectory_id))


def _branch_actions(
    config: Mapping[str, Any],
    trajectory_id: int,
    threshold_index: int,
) -> list[tuple[str, LifecycleAction]]:
    seed = int(config["seed"]) + int(trajectory_id) * 1009 + int(threshold_index) * 100003
    cccv_unit = qmc.LatinHypercube(d=1, seed=seed).random(2)
    cccv_rates = qmc.scale(cccv_unit, [config["cccv_rate_bounds"][0]], [config["cccv_rate_bounds"][1]])
    mscc_unit = qmc.LatinHypercube(d=4, seed=seed + 1).random(3)
    mscc_rates = qmc.scale(mscc_unit, config["action_low"], config["action_high"])
    actions: list[tuple[str, LifecycleAction]] = []
    for values in cccv_rates:
        rate = float(values[0])
        actions.append(("cccv", LifecycleAction(rate, rate, rate, rate)))
    actions.extend(("mscccv", LifecycleAction.from_array(values)) for values in mscc_rates)
    return actions


def _branch_replacement_actions(
    config: Mapping[str, Any],
    trajectory_id: int,
    threshold_index: int,
    branch_index: int,
    protocol_family: str,
) -> list[LifecycleAction]:
    count = int(config["max_replacement_attempts"])
    seed = (
        int(config["seed"])
        + int(trajectory_id) * 1009
        + int(threshold_index) * 100003
        + int(branch_index) * 1000003
        + 7000001
    )
    dimension = 1 if protocol_family == "cccv" else 4
    unit = qmc.Sobol(d=dimension, scramble=True, seed=seed).random_base2(m=3)
    if protocol_family == "cccv":
        scaled = qmc.scale(
            unit,
            [config["cccv_rate_bounds"][0]],
            [config["cccv_rate_bounds"][1]],
        )
        return [LifecycleAction(float(row[0]), float(row[0]), float(row[0]), float(row[0])) for row in scaled[:count]]
    scaled = qmc.scale(unit, config["action_low"], config["action_high"])
    return [LifecycleAction.from_array(row) for row in scaled[:count]]


def _as_arrays(accumulated: dict[str, list[Any]], metadata: Mapping[str, Any]) -> dict[str, np.ndarray]:
    arrays = {
        "states": np.asarray(accumulated["states"], dtype=np.float32).reshape(-1, 10),
        "actions": np.asarray(accumulated["actions"], dtype=np.float32).reshape(-1, 4),
        "contexts": np.asarray(accumulated["contexts"], dtype=np.float32).reshape(-1, 1),
        "next_states": np.asarray(accumulated["next_states"], dtype=np.float32).reshape(-1, 10),
        "diagnostics": np.asarray(accumulated["diagnostics"], dtype=np.float32).reshape(-1, 3),
        "risks": np.asarray(accumulated["risks"], dtype=np.float32).reshape(-1, 3),
        "priv_obs": np.asarray(accumulated["priv_obs"], dtype=np.float32).reshape(-1, 6),
        "trajectory_ids": np.asarray(accumulated["trajectory_ids"], dtype=np.int32),
        "cycle_indices": np.asarray(accumulated["cycle_indices"], dtype=np.int32),
        "protocol_family": np.asarray(accumulated["protocol_family"], dtype=np.uint8),
        "sample_kind": np.asarray(accumulated["sample_kind"], dtype=np.uint8),
        "parent_trajectory_ids": np.asarray(accumulated["parent_trajectory_ids"], dtype=np.int32),
    }
    arrays.update(
        {
            "eol_reached": np.asarray(int(bool(metadata["eol_reached"])), dtype=np.uint8),
            "cycles_completed": np.asarray(int(metadata["cycles_completed"]), dtype=np.int32),
            "final_soh": np.asarray(float(metadata["final_soh"]), dtype=np.float64),
        }
    )
    return arrays


class EOLTrajectoryRunner:
    def __init__(
        self,
        config: Mapping[str, Any],
        storage_root: str | Path,
        backend: Any,
        *,
        config_hash: str | None = None,
        inventory_hash: str | None = None,
    ):
        self.config = dict(config)
        self.storage_root = Path(storage_root)
        self.backend = backend
        self.config_hash = config_hash or _stable_hash(self.config)
        self.inventory_hash = inventory_hash or "test-inventory"

    def run(
        self,
        spec: EOLTrajectorySpec,
        attempt: Mapping[str, Any],
        *,
        resume: bool = True,
        solver_profile: SolverProfile | str = SolverProfile.IDAKLU_DEFAULT,
        max_cycles_override: int | None = None,
    ) -> TrajectoryRunSummary:
        attempt_index = int(attempt.get("attempt_index", 0))
        attempt_dir = (
            self.storage_root
            / "attempts"
            / f"trajectory_{spec.trajectory_id:06d}"
            / f"attempt_{attempt_index:02d}"
        )
        checkpoint_path = attempt_dir / "checkpoint.pkl"
        accumulated = _empty_accumulated()
        crossed: set[float] = set()
        cycle_index = 0
        state = LifecycleState(100.0, 0.03, spec.ambient_temperature_k, 0.0)
        last_solution = None
        if resume and checkpoint_path.exists():
            checkpoint = load_checkpoint(checkpoint_path, self.config_hash, self.inventory_hash)
            accumulated = checkpoint.accumulated
            crossed = set(checkpoint.crossed_branch_thresholds)
            cycle_index = checkpoint.cycle_index
            state = checkpoint.state
            last_solution = checkpoint.last_solution

        max_cycles = int(max_cycles_override or self.config["max_cycles"])
        checkpoint_interval = int(self.config["checkpoint_interval_cycles"])
        thresholds = [float(value) for value in self.config["branch_soh_pct"]]
        profile = SolverProfile(solver_profile)
        eol_reached = state.soh <= float(self.config["eol_soh_pct"])
        while cycle_index < max_cycles and not eol_reached:
            source_state = state
            try:
                result = self.backend.run_cycle(spec, source_state, last_solution, profile)
            except Exception as error:
                raise BackboneSimulationError(cycle_index + 1, source_state, error) from error
            cycle_index += 1
            _append_transition(
                accumulated,
                state=source_state,
                action=spec.action,
                ambient_temperature_k=spec.ambient_temperature_k,
                result=result,
                trajectory_id=spec.trajectory_id,
                cycle_index=cycle_index,
                protocol_family=spec.protocol_family,
                sample_kind=0,
            )
            state = result.next_state
            last_solution = result.last_solution

            for threshold_index, threshold in enumerate(thresholds):
                if threshold in crossed or not (source_state.soh > threshold >= state.soh):
                    continue
                branch_state = state
                branch_starting_solution = last_solution
                for branch_index, (family, action) in enumerate(
                    _branch_actions(self.config, spec.trajectory_id, threshold_index)
                ):
                    branch_spec = replace(
                        spec,
                        simulation_attempt_id=f"{spec.simulation_attempt_id}-b{threshold_index}-{branch_index}",
                        protocol_family=family,
                        action=action,
                    )
                    branch_spec, branch_result = self._run_branch_with_recovery(
                        branch_spec,
                        branch_state,
                        branch_starting_solution,
                        profile,
                        threshold,
                        threshold_index,
                        branch_index,
                    )
                    _append_transition(
                        accumulated,
                        state=branch_state,
                        action=branch_spec.action,
                        ambient_temperature_k=spec.ambient_temperature_k,
                        result=branch_result,
                        trajectory_id=spec.trajectory_id,
                        cycle_index=cycle_index,
                        protocol_family=family,
                        sample_kind=1,
                    )
                crossed.add(threshold)

            eol_reached = state.soh <= float(self.config["eol_soh_pct"])
            if cycle_index % checkpoint_interval == 0:
                self._save_checkpoint(
                    checkpoint_path,
                    cycle_index,
                    state,
                    crossed,
                    accumulated,
                    profile,
                    attempt,
                    last_solution,
                )

        self._save_checkpoint(
            checkpoint_path,
            cycle_index,
            state,
            crossed,
            accumulated,
            profile,
            attempt,
            last_solution,
        )
        status = "complete" if eol_reached else "incomplete"
        if eol_reached:
            shard_path = self.storage_root / "trajectories" / f"trajectory_{spec.trajectory_id:06d}.npz"
        else:
            shard_path = attempt_dir / "incomplete" / f"trajectory_{spec.trajectory_id:06d}.npz"
        arrays = _as_arrays(
            accumulated,
            {
                "eol_reached": eol_reached,
                "cycles_completed": cycle_index,
                "final_soh": state.soh,
            },
        )
        save_trajectory_shard(shard_path, arrays, trajectory_id=spec.trajectory_id)
        checkpoint_path.unlink(missing_ok=True)
        return TrajectoryRunSummary(
            trajectory_id=spec.trajectory_id,
            status=status,
            eol_reached=eol_reached,
            cycles_completed=cycle_index,
            final_soh=float(state.soh),
            branch_count=len(accumulated["sample_kind"]) - cycle_index,
            shard_path=shard_path,
        )

    def _run_branch_with_recovery(
        self,
        branch_spec: EOLTrajectorySpec,
        branch_state: LifecycleState,
        branch_starting_solution: Any,
        profile: SolverProfile,
        threshold: float,
        threshold_index: int,
        branch_index: int,
    ) -> tuple[EOLTrajectorySpec, PhysicalCycleResult]:
        last_error: Exception | None = None
        profiles = [profile]
        if profile is not SolverProfile.CASADI_CONSERVATIVE:
            profiles.append(SolverProfile.CASADI_CONSERVATIVE)
        for candidate_profile in profiles:
            try:
                return branch_spec, self.backend.run_cycle(
                    branch_spec,
                    branch_state,
                    branch_starting_solution,
                    candidate_profile,
                )
            except Exception as error:
                last_error = error
                self._record_branch_failure(
                    branch_spec,
                    threshold,
                    branch_index,
                    candidate_profile,
                    error,
                    replacement_index=None,
                )

        replacements = _branch_replacement_actions(
            self.config,
            branch_spec.trajectory_id,
            threshold_index,
            branch_index,
            branch_spec.protocol_family,
        )
        for replacement_index, action in enumerate(replacements, start=1):
            replacement_spec = replace(
                branch_spec,
                simulation_attempt_id=f"{branch_spec.simulation_attempt_id}-sobol-{replacement_index}",
                action=action,
                sampler="sobol_branch_replacement",
            )
            for candidate_profile in (
                SolverProfile.IDAKLU_DEFAULT,
                SolverProfile.CASADI_CONSERVATIVE,
            ):
                try:
                    return replacement_spec, self.backend.run_cycle(
                        replacement_spec,
                        branch_state,
                        branch_starting_solution,
                        candidate_profile,
                    )
                except Exception as error:
                    last_error = error
                    self._record_branch_failure(
                        replacement_spec,
                        threshold,
                        branch_index,
                        candidate_profile,
                        error,
                        replacement_index=replacement_index,
                    )
        assert last_error is not None
        raise BranchSimulationError(threshold, branch_spec, last_error) from last_error

    def _record_branch_failure(
        self,
        spec: EOLTrajectorySpec,
        threshold: float,
        branch_index: int,
        profile: SolverProfile,
        error: Exception,
        *,
        replacement_index: int | None,
    ) -> None:
        append_jsonl_locked(
            self.storage_root / "failures" / "failed_branches.jsonl",
            {
                "trajectory_id": spec.trajectory_id,
                "simulation_attempt_id": spec.simulation_attempt_id,
                "threshold_soh_pct": threshold,
                "branch_index": branch_index,
                "replacement_index": replacement_index,
                "protocol_family": spec.protocol_family,
                "action": spec.action.to_array(),
                "sampler": spec.sampler,
                "solver_profile": profile.value,
                "message": str(error),
                "traceback": "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                ),
            },
        )

    def _save_checkpoint(
        self,
        path: Path,
        cycle_index: int,
        state: LifecycleState,
        crossed: set[float],
        accumulated: dict[str, list[Any]],
        profile: SolverProfile,
        attempt: Mapping[str, Any],
        last_solution: Any,
    ) -> None:
        save_checkpoint(
            path,
            cycle_index=cycle_index,
            state=state,
            crossed_branch_thresholds=tuple(sorted(crossed, reverse=True)),
            accumulated=accumulated,
            solver_profile=profile.value,
            attempt_metadata=dict(attempt),
            config_hash=self.config_hash,
            inventory_hash=self.inventory_hash,
            last_solution=last_solution,
        )
