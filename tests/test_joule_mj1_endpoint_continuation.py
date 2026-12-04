"""Component tests for the endpoint multi-cycle MSCC continuation.

These tests use only toy checkpoint/engine/forward objects. They do not build
PyBaMM models, run a DFN solve, sample a posterior, or submit Slurm jobs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _module():
    from mscc_simulation import endpoint_continuation as module

    return module


class _Result:
    def __init__(
        self,
        status: str,
        *,
        phase: str = "mscc_cycle",
        terminal_reason: str = "named_event_reached",
        degradation: dict | None = None,
        failure_message: str | None = None,
        traceback: str | None = None,
    ) -> None:
        self.status = status
        self.phase = phase
        self.terminal_reason = terminal_reason
        self.degradation = degradation or {}
        self.failure_message = failure_message
        self.traceback = traceback

    def as_record(self) -> dict:
        return {
            "status": self.status,
            "phase": self.phase,
            "terminal_reason": self.terminal_reason,
            "observation": {"soc_fraction": 0.1},
            "trajectory": [],
            "degradation": dict(self.degradation),
            "failure_message": self.failure_message,
            "traceback": self.traceback,
        }


class _FakeEngine:
    def __init__(
        self,
        *,
        fail_at: int | None = None,
        raise_at: int | None = None,
        prepare_status: str = "completed",
    ) -> None:
        self._zero_anchor_discharge_capacity_ah = 3.1
        self._model_time_s = 1000.0
        self.boundary = SimpleNamespace(accessible_fraction=0.97)
        self._pending_handoff = SimpleNamespace(source_fraction=0.97, target_fraction=0.96)
        self.mechanical_lam_increment_mol = 1.0e-8
        self.fail_at = fail_at
        self.raise_at = raise_at
        self.prepare_status = prepare_status
        self.prepare_calls = 0
        self.actions: list[tuple[float, ...]] = []

    def prepare_from_rpt_endpoint(self) -> _Result:
        self.prepare_calls += 1
        if self.prepare_status != "completed":
            return _Result(
                self.prepare_status,
                phase="preparation",
                terminal_reason="preparation_10pct_soc_event_not_reached",
                failure_message="preparation solver failure",
                traceback="preparation traceback",
            )
        return _Result("completed", phase="preparation", terminal_reason="prepared_at_10pct_soc")

    def run_cycle(self, action) -> _Result:
        cycle_number = len(self.actions) + 1
        self.actions.append(tuple(action))
        if self.raise_at == cycle_number:
            raise RuntimeError("simulated engine exception")
        self._model_time_s += 600.0
        if cycle_number >= 2:
            self.boundary = SimpleNamespace(accessible_fraction=0.96)
            self._pending_handoff = SimpleNamespace(
                source_fraction=0.96, target_fraction=0.95
            )
            self.mechanical_lam_increment_mol += 1.0e-9
        if self.fail_at == cycle_number:
            return _Result(
                "solver_failure",
                terminal_reason="named_event_or_solver_failure",
                failure_message="cycled solver failure",
                traceback="cycle traceback",
            )
        return _Result(
            "completed",
            degradation={"sei_mol": 1.0e-9 * cycle_number},
        )


class _CapacityFakeEngine(_FakeEngine):
    def __init__(self, *, cycle_number: int = 0, fork_counter: list[int] | None = None):
        super().__init__()
        self.cycle_number = cycle_number
        self.fork_counter = fork_counter if fork_counter is not None else []
        self.measurement_protocols: list[str] = []

    def fork(self):
        self.fork_counter.append(self.cycle_number)
        return _CapacityFakeEngine(
            cycle_number=self.cycle_number,
            fork_counter=self.fork_counter,
        )

    def run_cycle(self, action):
        result = super().run_cycle(action)
        if result.status == "completed":
            self.cycle_number += 1
        return result

    def run_0p1c_capacity_qv_diagnostic(
        self, *, observation_qv=None, anchor_discharge_capacity_ah=None
    ):
        self.measurement_protocols.append("diagnostic_0p1c_cc_cv")
        return {
            "status": "completed",
            "discharge_capacity_ah": 3.2 - 0.01 * self.cycle_number,
            "qv_summary": {"status": "completed", "model_capacity_ah": 3.2 - 0.01 * self.cycle_number},
            "full_rpt_protocol_complete": False,
            "checkpoint_exported": False,
        }

    def run_0p1c_nominal_rpt_capacity_measurement(
        self, *, rpt_cycle, reference, method_contract=None, observation_qv=None, anchor_discharge_capacity_ah=None
    ):
        self.measurement_protocols.append("nominal_rpt_0p1c_mode")
        return {
            "status": "completed",
            "discharge_capacity_ah": 3.2 - 0.01 * self.cycle_number,
            "qv_summary": {"status": "completed", "model_capacity_ah": 3.2 - 0.01 * self.cycle_number},
            "full_rpt_protocol_complete": False,
            "checkpoint_exported": False,
        }

    def run_nominal_rpt_and_export_checkpoint(
        self, *, rpt_cycle, reference, method_contract=None, checkpoint_dir=None,
        observation_qv=None, anchor_discharge_capacity_ah=None
    ):
        self.measurement_protocols.append("nominal_rpt_two_mode")
        return {
            "status": "completed",
            "discharge_capacity_ah": 3.2 - 0.01 * self.cycle_number,
            "qv_summary": {"status": "completed", "model_capacity_ah": 3.2 - 0.01 * self.cycle_number},
            "full_rpt_protocol_complete": True,
            "checkpoint_exported": False,
        }


class _FakeCheckpoint:
    pass


def _fake_context():
    return SimpleNamespace(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        model_time_s=66985.9,
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=(-18.0,) * 7,
        sei_reference_thickness_m=4.8e-9,
    )


def _fake_corrected():
    return SimpleNamespace(
        state_kind="explicit_endpoint_state_correction",
        delta_particle_lithium_mol=1.0e-3,
        inventories_before={"negative_particles_mol": 0.1},
        inventories_after={"negative_particles_mol": 0.101},
        provenance={"state_kind": "explicit_endpoint_state_correction", "cell_id": 1},
    )


def _fake_chain(engine, *, status: str = "completed"):
    calls = []

    def chain(
        request,
        *,
        forward,
        accessible_fraction,
        reference,
        rpt_run_kwargs,
        engine_kwargs,
    ):
        calls.append(
            {
                "request": request,
                "forward": forward,
                "accessible_fraction": accessible_fraction,
                "reference": reference,
                "rpt_run_kwargs": rpt_run_kwargs,
                "engine_kwargs": engine_kwargs,
            }
        )
        return {
            "status": status,
            "failure_message": None if status == "completed" else "rpt tail failed",
            "engine": engine,
            "anchor": 3.0,
            "model_time_s": 67000.0,
            "qv_diagnostic": {"status": "completed", "encoded_qv_rmse": 0.01},
            "corrected": _fake_corrected(),
            "corrected_handoff_delta": {"negative_particles_mol": 1.0e-4},
            "rpt": {"status": "completed", "completed_model_time_s": 14.0},
        }

    chain.calls = calls
    return chain


def _fake_target():
    module = _module()
    return module.ContinuationTarget(
        request=SimpleNamespace(sampling_parameter_names=("a",) * 11),
        forward=SimpleNamespace(name="forward"),
        accessible_fraction=0.97,
        reference={"reference_id": "cell_1_fresh_first_logged_voltage"},
        rpt_run_kwargs={"boundary": "boundary-object"},
        engine_kwargs={"solver_factory": "solver-factory"},
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Action schedule contract
# ---------------------------------------------------------------------------


def test_normalize_action_schedule_requires_explicit_four_rate_actions():
    module = _module()

    assert module.normalize_action_schedule([[1.5, 1, 0.75, 0.5]]) == (
        (1.5, 1.0, 0.75, 0.5),
    )

    with pytest.raises(ValueError, match="at least one cycle"):
        module.normalize_action_schedule([])
    with pytest.raises(ValueError, match="exactly four"):
        module.normalize_action_schedule([(1.0, 1.0, 1.0)])
    with pytest.raises(ValueError, match="within"):
        module.normalize_action_schedule([(0.4, 1.0, 1.0, 1.0)])
    with pytest.raises(ValueError, match="within"):
        module.normalize_action_schedule([(1.0, 1.0, 1.6, 1.0)])
    with pytest.raises(ValueError, match="finite real"):
        module.normalize_action_schedule([(True, 1.0, 1.0, 1.0)])


def test_load_action_schedule_accepts_explicit_per_cycle_actions():
    module = _module()
    config = {
        "action_schedule": {
            "cycles": 2,
            "actions": [[1.5, 1, 0.75, 0.5], [1.0, 1.0, 1.0, 1.0]],
        }
    }

    schedule = module.load_action_schedule(config)

    assert schedule == ((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0))


def test_load_action_schedule_rejects_missing_or_mismatched_actions():
    module = _module()

    with pytest.raises(ValueError, match="action_schedule"):
        module.load_action_schedule({})
    with pytest.raises(ValueError, match="explicit per-cycle actions"):
        module.load_action_schedule({"action_schedule": {"cycles": 2}})
    with pytest.raises(ValueError, match="must equal"):
        module.load_action_schedule(
            {
                "action_schedule": {
                    "cycles": 3,
                    "actions": [[1.0, 1.0, 1.0, 1.0]],
                }
            }
        )
    with pytest.raises(ValueError, match="positive integer"):
        module.load_action_schedule(
            {
                "action_schedule": {
                    "cycles": True,
                    "actions": [[1.0, 1.0, 1.0, 1.0]],
                }
            }
        )


# ---------------------------------------------------------------------------
# Checkpoint/context loading
# ---------------------------------------------------------------------------


def test_load_context_uses_injected_loader_and_factory():
    module = _module()
    checkpoint = _FakeCheckpoint()
    context = _fake_context()
    calls = []

    def loader(path):
        calls.append(("load", path))
        return checkpoint

    def factory(value):
        calls.append(("context", value))
        return context

    loaded_checkpoint, loaded_context = module.load_endpoint_continuation_context(
        "checkpoint.json",
        checkpoint_loader=loader,
        context_factory=factory,
    )

    assert loaded_checkpoint is checkpoint
    assert loaded_context is context
    assert calls == [("load", Path("checkpoint.json")), ("context", checkpoint)]


def test_load_context_rejects_a_checkpoint_that_already_has_an_soc_anchor():
    module = _module()
    context = _fake_context()
    context.soc_zero_anchor_discharge_capacity_ah = 3.0

    with pytest.raises(ValueError, match="SOC anchor"):
        module.load_endpoint_continuation_context(
            "checkpoint.json",
            checkpoint_loader=lambda path: _FakeCheckpoint(),
            context_factory=lambda checkpoint: context,
        )


# ---------------------------------------------------------------------------
# Per-cycle schedule execution
# ---------------------------------------------------------------------------


def test_run_schedule_writes_each_cycle_with_engine_state_and_degradation(tmp_path):
    module = _module()
    engine = _FakeEngine()
    schedule = ((1.5, 1.0, 0.75, 0.5), (1.5, 1.0, 0.75, 0.5))

    summary = module.run_mscc_cycle_schedule(engine, schedule, output_dir=tmp_path)

    assert summary["status"] == "completed"
    assert summary["expected_cycles"] == 2
    assert summary["attempted_cycles"] == 2
    assert summary["completed_cycles"] == 2
    assert summary["failed_cycles"] == 0
    assert summary["not_attempted_cycles"] == 0
    assert engine.actions == list(schedule)

    first = _read(tmp_path / "mscc_cycle_001.json")
    second = _read(tmp_path / "mscc_cycle_002.json")
    assert first["cycle_number"] == 1
    assert first["action"] == [1.5, 1.0, 0.75, 0.5]
    assert first["status"] == "completed"
    assert first["result"]["degradation"] == {"sei_mol": 1.0e-9}
    assert first["engine_state"]["soc_zero_anchor_discharge_capacity_ah"] == 3.1
    assert first["engine_state"]["model_time_s"] == 1600.0
    assert first["engine_state"]["boundary_accessible_fraction"] == 0.97
    assert first["engine_state"]["pending_handoff_source_fraction"] == 0.97
    assert first["engine_state"]["pending_handoff_target_fraction"] == 0.96
    assert first["engine_state"]["mechanical_lam_increment_mol"] == 1.0e-8

    assert second["engine_state"]["boundary_accessible_fraction"] == 0.96
    assert second["engine_state"]["mechanical_lam_increment_mol"] == pytest.approx(1.1e-8)
    assert second["result"]["degradation"] == {"sei_mol": 2.0e-9}


def test_run_schedule_stops_on_first_failure_and_marks_remaining_not_attempted(tmp_path):
    module = _module()
    engine = _FakeEngine(fail_at=2)
    schedule = (
        (1.5, 1.0, 0.75, 0.5),
        (1.5, 1.0, 0.75, 0.5),
        (1.0, 1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0),
    )

    summary = module.run_mscc_cycle_schedule(engine, schedule, output_dir=tmp_path)

    assert summary["status"] == "cycle_failed"
    assert summary["attempted_cycles"] == 2
    assert summary["completed_cycles"] == 1
    assert summary["failed_cycles"] == 1
    assert summary["not_attempted_cycles"] == 2
    assert engine.actions == list(schedule[:2])
    assert summary["first_failure"]["cycle_number"] == 2
    assert summary["first_failure"]["status"] == "solver_failure"
    assert summary["first_failure"]["failure_message"] == "cycled solver failure"

    failed = _read(tmp_path / "mscc_cycle_002.json")
    assert failed["status"] == "solver_failure"
    assert failed["result"]["traceback"] == "cycle traceback"
    for cycle_number in (3, 4):
        record = _read(tmp_path / f"mscc_cycle_{cycle_number:03d}.json")
        assert record["status"] == "not_attempted"
        assert record["reason"] == "prior_cycle_did_not_complete"
        assert record["engine_state"] is None


def test_run_schedule_records_exceptions_without_retry(tmp_path):
    module = _module()
    engine = _FakeEngine(raise_at=1)

    summary = module.run_mscc_cycle_schedule(
        engine,
        ((1.5, 1.0, 0.75, 0.5), (1.5, 1.0, 0.75, 0.5)),
        output_dir=tmp_path,
    )

    assert summary["status"] == "cycle_failed"
    assert summary["attempted_cycles"] == 1
    assert summary["failed_cycles"] == 1
    assert len(engine.actions) == 1
    first = _read(tmp_path / "mscc_cycle_001.json")
    assert first["status"] == "exception"
    assert "simulated engine exception" in first["traceback"]
    assert _read(tmp_path / "mscc_cycle_002.json")["status"] == "not_attempted"


# ---------------------------------------------------------------------------
# Full chain: tail -> preparation -> schedule
# ---------------------------------------------------------------------------


def test_run_continuation_runs_tail_preparation_and_each_action(tmp_path):
    module = _module()
    checkpoint = _FakeCheckpoint()
    context = _fake_context()
    engine = _FakeEngine()
    chain = _fake_chain(engine)
    target = _fake_target()
    schedule = ((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0))

    summary = module.run_continuation_from_context(
        checkpoint,
        context,
        target=target,
        action_schedule=schedule,
        output_dir=tmp_path,
        chain_runner=chain,
    )

    assert summary["status"] == "completed"
    assert engine.prepare_calls == 1
    assert engine.actions == list(schedule)
    assert len(chain.calls) == 1
    assert chain.calls[0]["accessible_fraction"] == 0.97
    assert chain.calls[0]["reference"] == target.reference

    tail = _read(tmp_path / module.RPT_TAIL_FILENAME)
    assert tail["status"] == "completed"
    assert tail["anchor_discharge_capacity_ah"] == 3.0
    assert tail["corrected"]["state_kind"] == "explicit_endpoint_state_correction"
    assert tail["corrected"]["delta_particle_lithium_mol"] == 1.0e-3
    assert tail["parameter_truth_available"] is False

    preparation = _read(tmp_path / module.PREPARATION_FILENAME)
    assert preparation["status"] == "completed"

    summary_record = _read(tmp_path / module.SUMMARY_FILENAME)
    assert summary_record["status"] == "completed"
    assert summary_record["checkpoint"]["rpt_cycle"] == 200
    assert summary_record["anchor_discharge_capacity_ah"] == 3.0
    assert summary_record["preparation_status"] == "completed"
    assert summary_record["final_engine_state"]["model_time_s"] == 2200.0
    assert summary_record["long_run_physical_validation"] is False
    assert summary_record["parameter_truth_available"] is False
    assert [cycle["status"] for cycle in summary_record["cycles"]] == [
        "completed",
        "completed",
    ]


def test_run_continuation_opt_in_capacity_series_uses_same_state_forks(tmp_path):
    module = _module()
    engine = _CapacityFakeEngine()
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=(
            (1.5, 1.0, 0.75, 0.5),
            (1.0, 1.0, 1.0, 1.0),
        ),
        output_dir=tmp_path,
        chain_runner=_fake_chain(engine),
        run_per_cycle_capacity_measurement=True,
        capacity_measurement_repeats=2,
    )

    assert summary["status"] == "completed"
    assert summary["capacity_measurement_status"] == "completed"
    assert summary["capacity_measurement_expected_points"] == 3
    assert summary["capacity_measurement_completed_points"] == 3
    assert [row["cycle_number"] for row in summary["capacity_measurement_series"]] == [0, 1, 2]
    assert [row["repeat_count"] for row in summary["capacity_measurement_series"]] == [2, 1, 2]
    assert engine.actions == [(1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0)]
    assert engine.fork_counter == [0, 0, 1, 2, 2]
    assert (tmp_path / "capacity_measurement_000.json").is_file()
    assert (tmp_path / "capacity_measurement_001.json").is_file()
    assert (tmp_path / "capacity_measurement_002.json").is_file()
    assert _read(tmp_path / module.CAPACITY_MEASUREMENT_SUMMARY_FILENAME)["completed_points"] == 3


def test_run_continuation_capacity_series_marks_final_full_nominal_rpt(tmp_path):
    module = _module()
    engine = _CapacityFakeEngine()
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=_fake_chain(engine),
        run_per_cycle_capacity_measurement=True,
        capacity_measurement_reference={"cell_id": 1, "protocol_code": "MSCC"},
        capacity_measurement_rpt_cycle=300,
    )

    series = summary["capacity_measurement_series"]
    assert [row["measurement_protocol"] for row in series] == [
        "nominal_rpt_0p1c_mode",
        "nominal_rpt_two_mode",
    ]
    assert series[0]["full_nominal_rpt_complete"] is False
    assert series[1]["full_nominal_rpt_complete"] is True
    assert engine.fork_counter == [0, 1]


def test_run_continuation_start_only_capacity_series_reuses_terminal_rpt(tmp_path):
    module = _module()
    engine = _CapacityFakeEngine()
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=(
            (1.5, 1.0, 0.75, 0.5),
            (1.5, 1.0, 0.75, 0.5),
            (1.0, 1.0, 1.0, 1.0),
        ),
        output_dir=tmp_path,
        chain_runner=_fake_chain(engine),
        run_terminal_nominal_rpt=True,
        terminal_rpt_cycle=300,
        terminal_rpt_reference={"cell_id": 1, "protocol_code": "MSCC"},
        terminal_rpt_method_contract={"reference_rule": "test"},
        run_start_only_capacity_measurement=True,
        capacity_measurement_reference={"cell_id": 1, "protocol_code": "MSCC"},
        capacity_measurement_rpt_cycle=300,
        capacity_measurement_method_contract={"reference_rule": "test"},
    )

    assert summary["status"] == "completed"
    assert summary["capacity_measurement_status"] == "completed"
    assert summary["capacity_measurement_expected_points"] == 2
    assert [row["cycle_number"] for row in summary["capacity_measurement_series"]] == [0, 3]
    assert [row["measurement_protocol"] for row in summary["capacity_measurement_series"]] == [
        "nominal_rpt_0p1c_mode",
        "nominal_rpt_two_mode",
    ]
    assert engine.actions == [
        (1.5, 1.0, 0.75, 0.5),
        (1.5, 1.0, 0.75, 0.5),
        (1.0, 1.0, 1.0, 1.0),
    ]
    assert engine.fork_counter == [0]
    assert (tmp_path / "capacity_measurement_000.json").is_file()
    assert (tmp_path / "capacity_measurement_003.json").is_file()
    assert not (tmp_path / "capacity_measurement_001.json").exists()
    assert not (tmp_path / "capacity_measurement_002.json").exists()


def test_run_continuation_stops_after_rpt_failure_without_preparing(tmp_path):
    module = _module()
    engine = _FakeEngine()
    chain = _fake_chain(engine, status="rpt_failed")

    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0)),
        output_dir=tmp_path,
        chain_runner=chain,
    )

    assert summary["status"] == "rpt_failed"
    assert engine.prepare_calls == 0
    assert engine.actions == []
    assert not (tmp_path / module.PREPARATION_FILENAME).exists()
    assert _read(tmp_path / module.RPT_TAIL_FILENAME)["failure_message"] == "rpt tail failed"
    for cycle_number in (1, 2):
        record = _read(tmp_path / f"mscc_cycle_{cycle_number:03d}.json")
        assert record["status"] == "not_attempted"
        assert record["reason"] == "rpt_tail_failed"


def test_run_continuation_reload_gate_stops_before_preparation(tmp_path):
    import numpy as np

    module = _module()
    engine = _FakeEngine()
    target = _fake_target()
    target.request.observation_qv = np.column_stack(
        (np.linspace(0.0, 3.01 / 3.5, 100), np.zeros(100))
    )
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=target,
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=_fake_chain(engine),
        require_reload_capacity_within_5mah=True,
    )

    assert summary["status"] == "reload_capacity_failed"
    assert summary["reload_capacity_error_ah"] == pytest.approx(-0.01)
    assert summary["first_failure"]["status"] == "reload_capacity_exceeds_5mah"
    assert engine.prepare_calls == 0
    assert engine.actions == []
    assert _read(tmp_path / "mscc_cycle_001.json")["reason"] == "reload_capacity_gate_failed"


def test_run_continuation_stops_after_preparation_failure(tmp_path):
    module = _module()
    engine = _FakeEngine(prepare_status="solver_failure")
    chain = _fake_chain(engine)

    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=chain,
    )

    assert summary["status"] == "preparation_failed"
    assert engine.prepare_calls == 1
    assert engine.actions == []
    preparation = _read(tmp_path / module.PREPARATION_FILENAME)
    assert preparation["status"] == "solver_failure"
    assert preparation["failure_message"] == "preparation solver failure"
    cycle = _read(tmp_path / "mscc_cycle_001.json")
    assert cycle["status"] == "not_attempted"
    assert cycle["reason"] == "preparation_failed"


def test_run_endpoint_continuation_composes_loader_assemble_and_chain(tmp_path):
    module = _module()
    checkpoint = _FakeCheckpoint()
    context = _fake_context()
    engine = _FakeEngine()
    target = _fake_target()
    assembled = []

    def assemble(loaded_checkpoint, loaded_context):
        assembled.append((loaded_checkpoint, loaded_context))
        return target

    summary = module.run_endpoint_continuation(
        checkpoint_path="checkpoint.json",
        output_dir=tmp_path,
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        assemble=assemble,
        checkpoint_loader=lambda path: checkpoint,
        context_factory=lambda value: context,
        chain_runner=_fake_chain(engine),
    )

    assert summary["status"] == "completed"
    assert assembled == [(checkpoint, context)]
    assert engine.actions == [(1.5, 1.0, 0.75, 0.5)]


# ---------------------------------------------------------------------------
# Target assembly
# ---------------------------------------------------------------------------


def test_prepare_endpoint_targets_builds_one_candidate_and_forward():
    module = _module()
    parameter_values = object()
    builder_calls = []
    forward_calls = []

    def candidate_builder(**kwargs):
        builder_calls.append(kwargs)
        return SimpleNamespace(parameter_values=parameter_values)

    def forward_factory(values, seven_d):
        forward_calls.append((values, seven_d))
        return "corrected-forward"

    request = SimpleNamespace(
        sampling_parameter_names=tuple(f"p{i}" for i in range(11)),
        physical_parameters_by_name={f"p{i}": float(i) for i in range(11)},
    )
    seven_d = tuple(-10.0 - index for index in range(7))

    target = module.prepare_endpoint_targets(
        request=request,
        source_parameter_values="source-parameters",
        seven_d_log10_values=seven_d,
        seven_d_role="interval_posterior_mean",
        sei_reference_thickness_m=4.8e-9,
        accessible_fraction=0.97,
        reference={"reference_id": "r1"},
        rpt_run_kwargs={"boundary": "b"},
        engine_kwargs={"solver_factory": "s"},
        forward_factory=forward_factory,
        candidate_builder=candidate_builder,
    )

    assert len(builder_calls) == 1
    call = builder_calls[0]
    assert call["source_parameter_values"] == "source-parameters"
    assert call["sampling_parameter_names"] == request.sampling_parameter_names
    assert call["physical_parameters_by_name"] == request.physical_parameters_by_name
    assert call["seven_d_log10_values"] == seven_d
    assert call["seven_d_role"] == "interval_posterior_mean"
    assert call["sei_reference_thickness_m"] == 4.8e-9

    assert forward_calls == [(parameter_values, seven_d)]
    assert target.forward == "corrected-forward"
    assert target.candidate.parameter_values is parameter_values
    assert target.engine_kwargs["candidate"] is target.candidate
    assert target.rpt_run_kwargs["full_parameter_values"] is parameter_values
    assert target.rpt_run_kwargs["log10_7d_parameters"] == seven_d
    assert target.accessible_fraction == 0.97
    assert target.reference == {"reference_id": "r1"}


def test_prepare_endpoint_targets_preserves_native_7d_through_reload_then_targets_engine():
    module = _module()
    builder_calls = []
    forward_calls = []

    def candidate_builder(**kwargs):
        builder_calls.append(kwargs)
        role = kwargs["seven_d_role"]
        return SimpleNamespace(parameter_values=f"parameters-{role}", seven_d_role=role)

    def forward_factory(values, seven_d):
        forward_calls.append((values, seven_d))
        return f"forward-{values}"

    request = SimpleNamespace(
        sampling_parameter_names=tuple(f"p{i}" for i in range(11)),
        physical_parameters_by_name={f"p{i}": float(i) for i in range(11)},
    )
    native_seven_d = tuple(-18.0 - i for i in range(7))
    posterior_seven_d = tuple(-17.0 - i for i in range(7))
    target = module.prepare_endpoint_targets(
        request=request,
        source_parameter_values="native-parameter-values",
        seven_d_log10_values=posterior_seven_d,
        seven_d_role="posterior_validation_draw",
        sei_reference_thickness_m=4.8e-9,
        accessible_fraction=0.97,
        reference={"reference_id": "r1"},
        rpt_run_kwargs={"boundary": "b"},
        engine_kwargs={"solver_factory": "s"},
        forward_factory=forward_factory,
        rpt_tail_seven_d_log10_values=native_seven_d,
        rpt_tail_seven_d_role="native_checkpoint_preserved",
        candidate_builder=candidate_builder,
    )

    assert [call["seven_d_role"] for call in builder_calls] == [
        "posterior_validation_draw",
        "native_checkpoint_preserved",
    ]
    assert target.candidate.seven_d_role == "posterior_validation_draw"
    assert target.forward == "forward-parameters-native_checkpoint_preserved"
    assert forward_calls == [("parameters-native_checkpoint_preserved", native_seven_d)]
    assert target.rpt_run_kwargs["full_parameter_values"] == "parameters-native_checkpoint_preserved"
    assert target.rpt_run_kwargs["log10_7d_parameters"] == native_seven_d
    assert target.rpt_run_kwargs["_endpoint_rpt_tail_seven_d_role"] == "native_checkpoint_preserved"
    assert target.engine_kwargs["candidate"].seven_d_role == "posterior_validation_draw"


def test_rpt_tail_uses_native_seven_d_and_engine_uses_interval_posterior(monkeypatch):
    from mscc_simulation import endpoint_initial_state as endpoint_state
    from mscc_simulation.mscc_engine import JouleMj1MSCCEngine

    native_role = "native_checkpoint_preserved"
    posterior_candidate = SimpleNamespace(seven_d_role="posterior_validation_draw")
    native_role_seen = {}
    rpt_kwargs_seen = {}
    engine_kwargs_seen = {}

    def fake_corrected(request, *, forward, accessible_fraction, seven_d_role=None):
        native_role_seen["role"] = seven_d_role
        return SimpleNamespace(
            solution="corrected-start",
            provenance={
                "rpt_cycle": 300,
                "source_model_time_s": 1000.0,
                "initialization_semantics": "accepted_handoff_then_particle_projection",
            },
        )

    def fake_rpt(**kwargs):
        rpt_kwargs_seen.update(kwargs)
        return {
            "status": "completed",
            "batches": [{"forward": {"step_results": [{"discharge_capacity_ah": [3.07]}]}}],
            "continuation_solution": "native-rpt-tail-state",
            "final_boundary": "boundary",
            "final_handoff": "handoff",
            "mechanical_lam_increment_mol": 0.0,
            "completed_model_time_s": 200.0,
            "continuation_state_provenance": {},
        }

    def fake_engine(cls, **kwargs):
        engine_kwargs_seen.update(kwargs)
        return SimpleNamespace(_baseline_0p1c_discharge_capacity_ah=None)

    monkeypatch.setattr(endpoint_state, "build_endpoint_corrected_state", fake_corrected)
    monkeypatch.setattr(endpoint_state, "run_nominal_rpt", fake_rpt)
    monkeypatch.setattr(endpoint_state, "_endpoint_qv_diagnostic", lambda *_: {"status": "completed", "model_capacity_ah": 3.07})
    monkeypatch.setattr(JouleMj1MSCCEngine, "from_rpt_endpoint", classmethod(fake_engine))
    native_seven_d = tuple(-18.0 - i for i in range(7))
    posterior_seven_d = tuple(-17.0 - i for i in range(7))
    request = SimpleNamespace(native_context=SimpleNamespace(rpt_cycle=300), observation_qv=None)
    from mscc_simulation.mscc_endpoint_runtime import run_endpoint_rpt_and_prepare

    result = run_endpoint_rpt_and_prepare(
        request,
        forward="native-seven-d-forward",
        accessible_fraction=0.97,
        reference={},
        rpt_run_kwargs={
            "_endpoint_rpt_tail_seven_d_role": native_role,
            "log10_7d_parameters": native_seven_d,
        },
        engine_kwargs={"candidate": posterior_candidate},
    )

    assert result["status"] == "completed"
    assert native_role_seen["role"] == native_role
    assert rpt_kwargs_seen["log10_7d_parameters"] == native_seven_d
    assert engine_kwargs_seen["candidate"].seven_d_role == "posterior_validation_draw"
    assert engine_kwargs_seen["native_state"] == "native-rpt-tail-state"


def test_prepare_endpoint_targets_rejects_a_wrong_seven_d_length():
    module = _module()

    with pytest.raises(ValueError, match="seven"):
        module.prepare_endpoint_targets(
            request=SimpleNamespace(),
            source_parameter_values=None,
            seven_d_log10_values=(-18.0,),
            seven_d_role="interval_posterior_mean",
            sei_reference_thickness_m=4.8e-9,
            accessible_fraction=0.97,
            reference={},
            rpt_run_kwargs={},
            engine_kwargs={},
            forward_factory=lambda values, seven_d: None,
            candidate_builder=lambda **kwargs: None,
        )


# ---------------------------------------------------------------------------
# Thin CLI/config contract
# ---------------------------------------------------------------------------


def _cli_module():
    import importlib.util

    path = ROOT / "scripts/joule_mj1_adjacent_rpt_mscc.py"
    spec = importlib.util.spec_from_file_location(
        "joule_mj1_adjacent_rpt_mscc_cli", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_long_run_config_defines_an_explicit_disabled_schedule():
    import mscc_simulation.arbitrary_rpt_runner as runner_mod

    config = json.loads((ROOT / "configs/mscc_simulation.json").read_text(encoding="utf-8"))
    schedule = runner_mod.load_action_schedule(
        {
            "action_schedule": {
                "actions": [
                    [1.5, 1.0, 0.75, 0.5],
                    [1.5, 1.0, 0.75, 0.5],
                    [1.0, 1.0, 1.0, 1.0],
                ]
            }
        }
    )

    assert schedule == (
        (1.5, 1.0, 0.75, 0.5),
        (1.5, 1.0, 0.75, 0.5),
        (1.0, 1.0, 1.0, 1.0),
    )
    assert config["truth_available"] is False
    assert config["scientific_verdict_enabled"] is False
    assert config["protocol"]["cv_voltage_v"] == pytest.approx(4.2)
    assert config["protocol"]["cv_cutoff_a"] == pytest.approx(0.175)
    assert config["source_contracts"]["method_contract"] == "configs/internal/joule_mj1_rpt_protocol.json"


def test_long_run_config_rejects_a_verdict_or_absolute_checkpoint(tmp_path):
    cli = _cli_module()
    import mscc_simulation.arbitrary_rpt_runner as runner_mod

    bad_schedule_path = tmp_path / "bad_schedule.json"
    bad_schedule_path.write_text(json.dumps({"not_action_schedule": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="action_schedule"):
        cli._load_schedule_json(bad_schedule_path)

    with pytest.raises(ValueError, match="must be within"):
        runner_mod.load_action_schedule(
            {"action_schedule": {"actions": [[3.0, 1.0, 0.75, 0.5]]}}
        )


def test_run_continuation_runs_optional_terminal_0p1c_diagnostic(tmp_path):
    import numpy as np

    module = _module()

    class _DiagEngine(_FakeEngine):
        def __init__(self):
            super().__init__()
            self.diag_calls = []

        def run_0p1c_capacity_qv_diagnostic(
            self, *, observation_qv=None, anchor_discharge_capacity_ah=None
        ):
            self.diag_calls.append(
                {
                    "has_obs": observation_qv is not None,
                    "anchor": anchor_discharge_capacity_ah,
                }
            )
            self._model_time_s += 3600.0
            return {
                "status": "completed",
                "phase": "endpoint_0p1c_diagnostic",
                "discharge_capacity_ah": 3.05,
                "nominal_soh": 3.05 / 3.5,
                "soh_vs_anchor": 3.05 / float(anchor_discharge_capacity_ah),
                "anchor_discharge_capacity_ah": float(anchor_discharge_capacity_ah),
                "charge_time_s": 1800.0,
                "discharge_time_s": 1800.0,
                "model_time_s": self._model_time_s,
                "qv_summary": {
                    "status": "completed",
                    "model_capacity_ah": 3.05,
                    "encoded_qv_rmse": 0.012,
                },
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

    engine = _DiagEngine()
    chain = _fake_chain(engine)
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=300,
        source_phase="rpt300_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        model_time_s=70000.0,
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=(-18.0,) * 7,
        sei_reference_thickness_m=4.8e-9,
    )
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        context,
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=chain,
        run_terminal_0p1c_diagnostic=True,
        terminal_0p1c_observation_qv=np.zeros((100, 2), dtype=np.float32),
        rpt_tail_filename="rpt300_tail.json",
    )

    assert len(engine.diag_calls) == 1
    assert engine.diag_calls[0]["has_obs"] is True
    assert engine.diag_calls[0]["anchor"] == 3.0
    assert (tmp_path / "rpt300_tail.json").is_file()
    assert (tmp_path / module.TERMINAL_DIAGNOSTIC_FILENAME).is_file()
    assert summary["status"] == "completed"
    assert summary["final_engine_state"]["model_time_s"] == 1600.0
    assert summary["post_0p1c_diagnostic_engine_state"]["model_time_s"] == 5200.0
    assert summary["terminal_0p1c_diagnostic"]["status"] == "completed"
    assert summary["terminal_0p1c_diagnostic"]["discharge_capacity_ah"] == 3.05
    assert summary["terminal_0p1c_diagnostic"]["encoded_qv_rmse"] == 0.012
    assert summary["terminal_0p1c_diagnostic"]["source_matched"] is False


def test_run_continuation_exports_terminal_nominal_rpt_checkpoint(tmp_path):
    module = _module()

    class _RptEngine(_FakeEngine):
        def __init__(self):
            super().__init__()
            self.rpt_calls = []

        def run_nominal_rpt_and_export_checkpoint(
            self,
            *,
            rpt_cycle,
            reference,
            method_contract,
            checkpoint_dir=None,
            observation_qv=None,
            anchor_discharge_capacity_ah=None,
        ):
            self.rpt_calls.append({
                "rpt_cycle": rpt_cycle,
                "checkpoint_dir": str(checkpoint_dir),
                "anchor": anchor_discharge_capacity_ah,
            })
            self._model_time_s += 12000.0
            ckpt_file = tmp_path / "endpoint_full_charge" / "endpoint_checkpoint.json"
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            ckpt_file.write_text("{}", encoding="utf-8")
            return {
                "status": "completed",
                "phase": "endpoint_nominal_rpt",
                "rpt_cycle": int(rpt_cycle),
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpt_file),
                "discharge_capacity_ah": 3.09,
                "nominal_soh": 3.09 / 3.5,
                "soh_vs_anchor": 3.09 / float(anchor_discharge_capacity_ah),
                "anchor_discharge_capacity_ah": float(anchor_discharge_capacity_ah),
                "model_time_s": self._model_time_s,
                "qv_summary": {"status": "completed", "model_capacity_ah": 3.09, "encoded_qv_rmse": 0.011},
                "source_matched": False,
                "parameter_truth_available": False,
                "verdict_emitted": False,
            }

    engine = _RptEngine()
    chain = _fake_chain(engine)
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        model_time_s=70000.0,
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=(-18.0,) * 7,
        sei_reference_thickness_m=4.8e-9,
    )
    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        context,
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=chain,
        run_terminal_nominal_rpt=True,
        terminal_rpt_cycle=300,
        terminal_rpt_reference={"reference_id": "ref"},
        terminal_rpt_method_contract={"reference_rule": "rule"},
        terminal_checkpoint_dir=tmp_path / "endpoint_full_charge",
        rpt_tail_filename="rpt200_tail.json",
    )
    assert len(engine.rpt_calls) == 1
    assert engine.rpt_calls[0]["rpt_cycle"] == 300
    assert (tmp_path / module.TERMINAL_NOMINAL_RPT_FILENAME).is_file()
    assert summary["status"] == "completed"
    assert summary["terminal_nominal_rpt"]["checkpoint_exported"] is True
    assert summary["terminal_nominal_rpt"]["full_rpt_protocol_complete"] is True
    assert summary["terminal_nominal_rpt"]["discharge_capacity_ah"] == 3.09
    assert summary["terminal_nominal_rpt"]["source_matched"] is False


def test_continuation_uses_delta_baseline_for_soh_vs_anchor_when_cumulative_offset_present(tmp_path):
    module = _module()

    class _OffsetRptEngine(_FakeEngine):
        def run_nominal_rpt_and_export_checkpoint(
            self,
            *,
            rpt_cycle,
            reference,
            method_contract,
            checkpoint_dir=None,
            observation_qv=None,
            anchor_discharge_capacity_ah=None,
        ):
            ckpt_file = tmp_path / "endpoint_full_charge" / "endpoint_checkpoint.json"
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
            ckpt_file.write_text("{}", encoding="utf-8")
            return {
                "status": "completed",
                "phase": "endpoint_nominal_rpt",
                "rpt_cycle": int(rpt_cycle),
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpt_file),
                "discharge_capacity_ah": 3.30,
                "nominal_soh": 3.30 / 3.5,
                "soh_vs_anchor": 3.30 / float(anchor_discharge_capacity_ah),
                "anchor_discharge_capacity_ah": float(anchor_discharge_capacity_ah),
                "qv_summary": {"status": "completed", "model_capacity_ah": 3.30},
            }

    engine = _OffsetRptEngine()

    def _offset_chain(request, *, forward, accessible_fraction, reference, rpt_run_kwargs, engine_kwargs):
        return {
            "status": "completed",
            "failure_message": None,
            "engine": engine,
            "anchor": 3.16,  # Raw cumulative state value including -0.19 Ah offset before batch 0
            "anchor_delta_capacity_ah": 3.35,  # True 0.1C batch discharge capacity (capacity[-1] - capacity[0])
            "model_time_s": 67000.0,
            "qv_diagnostic": {"status": "completed", "model_capacity_ah": 3.35, "encoded_qv_rmse": 0.01},
            "corrected": _fake_corrected(),
            "corrected_handoff_delta": {"negative_particles_mol": 0.0},
            "rpt": {"status": "completed", "completed_model_time_s": 14.0},
        }

    summary = module.run_continuation_from_context(
        _FakeCheckpoint(),
        _fake_context(),
        target=_fake_target(),
        action_schedule=((1.5, 1.0, 0.75, 0.5),),
        output_dir=tmp_path,
        chain_runner=_offset_chain,
        run_terminal_nominal_rpt=True,
        terminal_rpt_cycle=400,
        terminal_rpt_reference={"reference_id": "ref"},
        terminal_rpt_method_contract={"reference_rule": "rule"},
        terminal_checkpoint_dir=tmp_path / "endpoint_full_charge",
    )
    assert summary["anchor_discharge_capacity_ah"] == 3.16
    assert summary["baseline_0p1c_discharge_capacity_ah"] == 3.35
    disk_rpt = _read(tmp_path / module.TERMINAL_NOMINAL_RPT_FILENAME)
    assert disk_rpt["anchor_discharge_capacity_ah"] == 3.35
    assert summary["terminal_nominal_rpt"]["soh_vs_anchor"] == pytest.approx(3.30 / 3.35)
