import json
from pathlib import Path

from degradation.eol_backend import SolverProfile
from degradation.eol_inventory import build_primary_inventory, build_replacement_inventory
from degradation.eol_recovery import (
    EXIT_COMPLETE,
    EXIT_EXHAUSTED,
    EXIT_GLOBAL_STOP,
    record_original_failure,
    resolve_matrix_index,
    run_logical_trajectory,
)
from degradation.eol_trajectory import TrajectoryRunSummary


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


class _FakeRunner:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def run(self, spec, attempt, **kwargs):
        self.calls.append((spec, dict(attempt), kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _complete(tmp_path, trajectory_id=0):
    return TrajectoryRunSummary(trajectory_id, "complete", True, 1000, 79.9, 25, tmp_path / "done.npz")


def test_same_action_retries_with_conservative_solver_before_replacement(tmp_path):
    config = _config()
    primary = build_primary_inventory(config)[:1]
    replacements = build_replacement_inventory(config)
    runner = _FakeRunner([RuntimeError("idaklu failed"), _complete(tmp_path)])

    exit_code = run_logical_trajectory(0, primary, replacements, config, tmp_path, runner=runner)

    assert exit_code == EXIT_COMPLETE
    assert len(runner.calls) == 2
    assert runner.calls[0][0].action == runner.calls[1][0].action == primary[0].action
    assert runner.calls[0][2]["solver_profile"] == SolverProfile.IDAKLU_DEFAULT
    assert runner.calls[1][2]["solver_profile"] == SolverProfile.CASADI_CONSERVATIVE
    assert runner.calls[1][2]["resume"] is True


def test_failed_primary_claims_only_same_stratum_sobol_and_keeps_logical_id(tmp_path):
    config = _config()
    primary = build_primary_inventory(config)[:1]
    all_replacements = build_replacement_inventory(config)
    runner = _FakeRunner(
        [RuntimeError("primary idaklu"), RuntimeError("primary casadi"), _complete(tmp_path)]
    )

    exit_code = run_logical_trajectory(0, primary, all_replacements, config, tmp_path, runner=runner)

    replacement_spec = runner.calls[2][0]
    assert exit_code == EXIT_COMPLETE
    assert replacement_spec.sampler == "sobol_replacement"
    assert replacement_spec.stratum_index == primary[0].stratum_index
    assert replacement_spec.trajectory_id == primary[0].trajectory_id
    assert replacement_spec.action != primary[0].action
    assert runner.calls[2][1]["replacement_of"] == primary[0].simulation_attempt_id


def test_five_failed_replacements_exhaust_logical_slot_and_preserve_failure_records(tmp_path):
    config = _config()
    primary = build_primary_inventory(config)[:1]
    replacements = build_replacement_inventory(config)
    runner = _FakeRunner([RuntimeError(f"failure-{index}") for index in range(12)])

    exit_code = run_logical_trajectory(0, primary, replacements, config, tmp_path, runner=runner)

    assert exit_code == EXIT_EXHAUSTED
    records = [json.loads(line) for line in (tmp_path / "failures" / "failed_trajectories.jsonl").read_text().splitlines()]
    assert {record["sampler"] for record in records} == {"latin_hypercube", "sobol_replacement"}
    assert records[0]["trajectory_id"] == 0
    assert all("traceback" in record and "solver_profile" in record for record in records)
    claimed_sources = {
        call[1]["replacement_source_id"]
        for call in runner.calls[2::2]
    }
    assert len(claimed_sources) == 5


def test_global_stop_triggers_on_301st_unique_primary_failure(tmp_path):
    stopped = False
    for trajectory_id in range(301):
        stopped = record_original_failure(
            tmp_path,
            {"trajectory_id": trajectory_id, "sampler": "latin_hypercube"},
            maximum_unique_failures=300,
        )
        assert stopped is (trajectory_id == 300)

    assert (tmp_path / "STOP_PRIMARY_FAILURE_RATE").exists()


def test_existing_global_stop_prevents_runner_from_starting(tmp_path):
    config = _config()
    primary = build_primary_inventory(config)[:1]
    (tmp_path / "STOP_PRIMARY_FAILURE_RATE").write_text("stop\n", encoding="utf-8")
    runner = _FakeRunner([])

    exit_code = run_logical_trajectory(
        0,
        primary,
        build_replacement_inventory(config),
        config,
        tmp_path,
        runner=runner,
    )

    assert exit_code == EXIT_GLOBAL_STOP
    assert runner.calls == []


def test_matrix_offset_resolves_global_index_and_rejects_out_of_range():
    assert resolve_matrix_index(None, array_task_id=17, matrix_offset=2000, total=6000) == 2017
    assert resolve_matrix_index(42, array_task_id=None, matrix_offset=5000, total=6000) == 42

    try:
        resolve_matrix_index(None, array_task_id=1000, matrix_offset=5000, total=6000)
    except ValueError as error:
        assert "outside" in str(error)
    else:
        raise AssertionError("out-of-range global matrix index was accepted")
