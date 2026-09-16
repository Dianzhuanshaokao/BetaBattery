import json
from pathlib import Path

import numpy as np
import pytest

import degradation.eol_trajectory as eol_trajectory
from degradation.eol_backend import PhysicalCycleResult
from degradation.eol_inventory import EOLTrajectorySpec
from degradation.eol_trajectory import BackboneSimulationError, EOLTrajectoryRunner
from lifecycle.contracts import LifecycleAction, LifecycleState, PrivilegedObservations, TransitionRisks


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


class _FakeBackend:
    def __init__(self, decrement=3.0, fail_once_at=None, permanently_fail_first_branch=False):
        self.decrement = decrement
        self.fail_once_at = fail_once_at
        self.permanently_fail_first_branch = permanently_fail_first_branch
        self.failed_branch_action = None
        self.failed = False
        self.calls = []
        self.backbone_action = None

    def run_cycle(self, spec, state, starting_solution=None, solver_profile="idaklu_default"):
        self.calls.append(
            {
                "family": spec.protocol_family,
                "action": tuple(spec.action.to_array()),
                "state": state.to_array(),
                "starting_solution": starting_solution,
                "solver_profile": str(solver_profile),
            }
        )
        cycle_number = int(starting_solution or 0) + 1
        is_backbone = self.backbone_action is None or tuple(spec.action.to_array()) == self.backbone_action
        if self.backbone_action is None:
            self.backbone_action = tuple(spec.action.to_array())
        if not is_backbone and self.permanently_fail_first_branch:
            if self.failed_branch_action is None:
                self.failed_branch_action = tuple(spec.action.to_array())
            if tuple(spec.action.to_array()) == self.failed_branch_action:
                raise RuntimeError("injected permanent branch failure")
        if is_backbone and self.fail_once_at == cycle_number and not self.failed:
            self.failed = True
            raise RuntimeError("injected cycle failure")
        next_state = LifecycleState(
            soh=state.soh - self.decrement,
            resistance_ohm=state.resistance_ohm + 0.001,
            temperature_k=state.temperature_k + 0.1,
            throughput_ah=state.throughput_ah + 1.48,
            lli_pct=state.lli_pct + 0.01,
            lam_ne_pct=state.lam_ne_pct + 0.02,
            lam_pe_pct=state.lam_pe_pct + 0.03,
            soh_trend=-self.decrement,
            resistance_trend=0.001,
            uncertainty_score=0.0,
        )
        return PhysicalCycleResult(
            next_state=next_state,
            diagnostics={"charging_time_hours": 1.0, "t_max_k": 300.0, "v_max_v": 4.2},
            risks=TransitionRisks(max(0.0, self.decrement), 0.1, 0.0),
            privileged_obs=PrivilegedObservations(-0.005, 1.0e-10, 1.0, 2.0, 0.03, 0.1),
            discharge_capacity_ah=0.74 * next_state.soh / 100.0,
            last_solution=cycle_number,
        )


def _config(**updates):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config.update(updates)
    return config


def _spec():
    return EOLTrajectorySpec(
        matrix_index=0,
        trajectory_id=0,
        simulation_attempt_id="lhs-000000",
        stratum_index=0,
        local_index=0,
        ambient_temperature_k=283.15,
        protocol_family="cccv",
        action=LifecycleAction(1.0, 1.0, 1.0, 1.0),
        sampler="latin_hypercube",
    )


def test_runner_reaches_eol_and_emits_matched_state_counterfactuals(tmp_path):
    backend = _FakeBackend(decrement=3.0)
    runner = EOLTrajectoryRunner(_config(max_cycles=20, checkpoint_interval_cycles=5), tmp_path, backend)

    summary = runner.run(_spec(), {"attempt_index": 0}, resume=False)

    assert summary.status == "complete"
    assert summary.eol_reached is True
    assert summary.cycles_completed == 7
    with np.load(summary.shard_path) as data:
        backbone = data["sample_kind"] == 0
        branches = data["sample_kind"] == 1
        assert np.count_nonzero(backbone) == 7
        assert np.count_nonzero(branches) == 25
        np.testing.assert_allclose(data["contexts"][:, 0], np.full(32, 283.15), rtol=0.0, atol=1.0e-5)
        np.testing.assert_array_equal(data["actions"][backbone], np.tile([1.0, 1.0, 1.0, 1.0], (7, 1)))
        for threshold_cycle in (1, 2, 4, 5, 6):
            at_checkpoint = branches & (data["cycle_indices"] == threshold_cycle)
            assert np.count_nonzero(at_checkpoint) == 5
            assert np.count_nonzero(data["protocol_family"][at_checkpoint] == 0) == 2
            assert np.count_nonzero(data["protocol_family"][at_checkpoint] == 1) == 3

    branch_calls = [call for call in backend.calls if call["action"] != (1.0, 1.0, 1.0, 1.0)]
    assert len(branch_calls) == 25
    for start_solution in (1, 2, 4, 5, 6):
        matched = [call for call in branch_calls if call["starting_solution"] == start_solution]
        assert len(matched) == 5
        assert len({tuple(call["state"]) for call in matched}) == 1
        next_backbone = next(
            call
            for call in backend.calls
            if call["action"] == (1.0, 1.0, 1.0, 1.0)
            and call["starting_solution"] == start_solution
        )
        assert next_backbone["state"] == matched[0]["state"]


def test_runner_marks_max_cycle_guard_as_incomplete(tmp_path):
    runner = EOLTrajectoryRunner(
        _config(max_cycles=5000, checkpoint_interval_cycles=1000),
        tmp_path,
        _FakeBackend(decrement=0.0),
    )

    summary = runner.run(_spec(), {"attempt_index": 0}, resume=False)

    assert summary.status == "incomplete"
    assert summary.eol_reached is False
    assert summary.cycles_completed == 5000
    assert "incomplete" in str(summary.shard_path)


def test_runner_checkpoints_at_intervals_and_final_completion(tmp_path, monkeypatch):
    saved_cycles = []
    real_save_checkpoint = eol_trajectory.save_checkpoint

    def recording_save_checkpoint(path, **kwargs):
        saved_cycles.append(kwargs["cycle_index"])
        return real_save_checkpoint(path, **kwargs)

    monkeypatch.setattr(eol_trajectory, "save_checkpoint", recording_save_checkpoint)
    runner = EOLTrajectoryRunner(
        _config(max_cycles=52, checkpoint_interval_cycles=25),
        tmp_path,
        _FakeBackend(decrement=0.1),
    )

    runner.run(_spec(), {"attempt_index": 0}, resume=False)

    assert saved_cycles == [25, 50, 52]


def test_runner_resumes_from_last_checkpoint_without_duplicate_rows(tmp_path):
    config = _config(max_cycles=30, checkpoint_interval_cycles=10)
    failing_backend = _FakeBackend(decrement=0.1, fail_once_at=12)
    runner = EOLTrajectoryRunner(config, tmp_path, failing_backend)
    with pytest.raises(BackboneSimulationError, match="injected cycle failure") as failure:
        runner.run(_spec(), {"attempt_index": 0}, resume=False)
    assert failure.value.cycle_index == 12
    assert failure.value.state.soh == pytest.approx(98.9)

    resumed_runner = EOLTrajectoryRunner(config, tmp_path, _FakeBackend(decrement=0.1))
    summary = resumed_runner.run(_spec(), {"attempt_index": 0}, resume=True)

    with np.load(summary.shard_path) as data:
        backbone_cycles = data["cycle_indices"][data["sample_kind"] == 0]
        np.testing.assert_array_equal(backbone_cycles, np.arange(1, 31))


def test_failed_branch_uses_same_family_replacement_without_discarding_backbone(tmp_path):
    backend = _FakeBackend(decrement=3.0, permanently_fail_first_branch=True)
    runner = EOLTrajectoryRunner(_config(max_cycles=20, checkpoint_interval_cycles=5), tmp_path, backend)

    summary = runner.run(_spec(), {"attempt_index": 0}, resume=False)

    assert summary.status == "complete"
    assert summary.cycles_completed == 7
    with np.load(summary.shard_path) as data:
        assert np.count_nonzero(data["sample_kind"] == 0) == 7
        assert np.count_nonzero(data["sample_kind"] == 1) == 25
    records = [
        json.loads(line)
        for line in (tmp_path / "failures" / "failed_branches.jsonl").read_text().splitlines()
    ]
    assert {record["protocol_family"] for record in records} == {"cccv"}
    assert {tuple(record["action"]) for record in records} == {backend.failed_branch_action}
    assert {record["solver_profile"] for record in records} == {
        "idaklu_default",
        "casadi_conservative",
    }
