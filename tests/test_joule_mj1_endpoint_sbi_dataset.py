from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from identification_11d.endpoint_sbi import EndpointRPTCondition
from identification_11d.endpoint_dataset import (
    CONDITION_FEATURE_NAMES,
    NATIVE_INVENTORY_NAMES,
    EndpointForwardFailure,
    EndpointSbiCandidate,
    EndpointSbiDatasetError,
    EndpointSbiProgressLedger,
    build_endpoint_sbi_candidate,
    build_endpoint_sbi_dataset,
    load_endpoint_sbi_dataset,
    save_endpoint_sbi_dataset,
)
from data_processing.mj1_raw_qv import load_config
from cccv_simulation.endpoint_state import (
    EndpointCheckpoint,
    EndpointStateProjectionInfeasible,
    NativeEndpointContext,
)
from scripts.joule_mj1_endpoint_sbi_dataset import _generate_candidates
from scripts import joule_mj1_endpoint_sbi_dataset as endpoint_dataset_cli


SEVEN_D = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
SEI_REFERENCE_M = 4.867e-9


def test_cli_endpoint_candidate_inputs_select_cell_query_and_role():
    from types import SimpleNamespace

    calls = []
    observation = np.ones((100, 2), dtype=np.float32)
    validation = SimpleNamespace(
        _observed_qv=lambda data_dir, *, cell_id, rpt_cycle: (
            calls.append((data_dir, cell_id, rpt_cycle)) or observation
        )
    )
    candidate_spec = {
        "cell_id": 22,
        "end_rpt_cycle": 200,
        "theta_log10": list(SEVEN_D),
        "candidate_role": "posterior_validation_draw",
    }
    context = SimpleNamespace(
        cell_id=22,
        rpt_cycle=200,
        seven_d_log10_values=SEVEN_D,
    )
    checkpoint_metadata = {
        "cell_id": 22,
        "rpt_cycle": 200,
        "seven_d_log10_values": list(SEVEN_D),
    }

    resolved_observation, seven_d, seven_d_role, rpt_cycle = (
        endpoint_dataset_cli._endpoint_candidate_inputs(
            validation,
            Path("/shared/data"),
            candidate_spec,
            context,
            checkpoint_metadata,
        )
    )

    assert calls == [(Path("/shared/data"), 22, 200)]
    assert resolved_observation is observation
    assert seven_d == SEVEN_D
    assert seven_d_role == "posterior_validation_draw"
    assert rpt_cycle == 200


def test_cli_resolves_shared_endpoint_entry_and_per_cell_prior_seed(tmp_path):
    from scripts import joule_mj1_endpoint_sbi_dataset as dataset_cli

    cohort_path = tmp_path / "shared.json"
    cohort_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_contracts": {"source_11d_interval_index": "index/intervals.json"},
                "scope": {
                    "target_rpt_cycle": 200,
                    "source_rpt_cycle": 100,
                    "attempts_per_endpoint": 1000,
                    "sampling_mode": "registered_p_phys",
                    "candidate_seed_policy": "1000 + cell_id",
                    "fixed_attempts_no_retry_or_replacement": True,
                },
                "cell_groups": {"train": [8], "validation": [], "test": []},
                "cell_endpoints": [
                    {
                        "cell_id": 8,
                        "group": "train",
                        "protocol_code": "M",
                        "protocol_history": "DMMHD",
                        "source_11d_role": "posterior_summary_mean_at_start_rpt",
                        "source_7d_role": "posterior_validation_draw",
                        "source_7d_draw_index": 0,
                        "source_7d_spec_path": "selection/cell_8_draw_0.json",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    candidate_spec_path = tmp_path / "selection/cell_8_draw_0.json"
    candidate_spec_path.parent.mkdir()
    candidate_spec_path.write_text(
        json.dumps({
            "cell_id": 8,
            "start_rpt_cycle": 100,
            "end_rpt_cycle": 200,
            "candidate_role": "posterior_validation_draw",
            "draw_index": 0,
            "protocol_code": "M",
            "protocol_history": "DMMHD",
            "initial_11d_source": "posterior_summary_mean_at_start_rpt",
            "theta_log10": [-18.0] * 7,
        }),
        encoding="utf-8",
    )

    entry = dataset_cli._resolve_shared_endpoint_task(
        cohort_path, 0, project_root=tmp_path
    )

    assert entry["cell_id"] == 8
    assert entry["group"] == "train"
    assert entry["candidate_count"] == 1000
    assert entry["sampling_mode"] == "prior"
    assert entry["prior_seed"] == 1008
    assert entry["source_rpt_cycle"] == 100
    assert entry["rpt_cycle"] == 200
    assert entry["source_7d_role"] == "posterior_validation_draw"
    assert entry["candidate_spec_path"] == (tmp_path / "selection/cell_8_draw_0.json").resolve()
    assert entry["interval_index_path"] == (tmp_path / "index/intervals.json").resolve()
    candidate_spec = json.loads(candidate_spec_path.read_text(encoding="utf-8"))
    assert dataset_cli._validate_shared_endpoint_candidate_spec(entry, candidate_spec) is None


@pytest.mark.parametrize("candidate_count", [3, 24])
def test_cli_local_candidate_generation_returns_candidates_and_no_prior_report(
    monkeypatch, candidate_count
):
    from identification_11d import endpoint_dataset as dataset_factory

    def make_candidate(candidate_id, coordinates, *, prior_config):
        return SimpleNamespace(candidate_id=candidate_id)

    monkeypatch.setattr(dataset_factory, "build_endpoint_sbi_candidate", make_candidate)
    prior_config = {"prior": {"parameters": [{"low": 0.0, "high": 1.0}] * 11}}

    candidates, prior_report = _generate_candidates(
        prior_config,
        (0.5,) * 11,
        candidate_count,
        sampling_mode="local",
    )

    assert len(candidates) == min(candidate_count, 23)
    assert [candidate.candidate_id for candidate in candidates] == list(range(len(candidates)))
    assert prior_report is None


def test_cli_prior_candidate_generation_preserves_sampler_report(monkeypatch):
    from identification_11d import endpoint_dataset as dataset_factory
    from identification_11d import startpoint_prior

    report = {"seed": 17, "accepted": 2}
    sampled = np.full((2, 11), 0.5)
    sampler_calls = []

    def sample_prior(prior_config, count, *, seed):
        sampler_calls.append((count, seed))
        return sampled, report

    def make_candidate(candidate_id, coordinates, *, prior_config):
        return SimpleNamespace(candidate_id=candidate_id)

    monkeypatch.setattr(startpoint_prior, "sample_prior", sample_prior)
    monkeypatch.setattr(dataset_factory, "build_endpoint_sbi_candidate", make_candidate)
    prior_config = {"prior": {"parameters": [{"low": 0.0, "high": 1.0}] * 11}}

    candidates, prior_report = _generate_candidates(
        prior_config,
        (0.5,) * 11,
        2,
        sampling_mode="prior",
        prior_seed=17,
    )

    assert len(candidates) == 2
    assert [candidate.candidate_id for candidate in candidates] == [0, 1]
    assert prior_report is report
    assert sampler_calls == [(2, 17)]


def _valid_coordinates(offset: float = 0.0) -> np.ndarray:
    """Registered 11D sampling coordinates well inside the joint physical prior."""
    return np.asarray(
        [-13.0 + offset, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
        dtype=np.float64,
    )


def _condition_qv() -> np.ndarray:
    q = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    v = np.linspace(1.0, 0.0, 100, dtype=np.float32)
    return np.column_stack((q, v)).astype(np.float32)


def _native_context() -> NativeEndpointContext:
    return NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="accepted_native_terminal_state",
        source_member="DM/DM_1.csv",
        native_solution=object(),
        boundary=object(),
        mechanical_lam_increment_mol=0.0,
        pending_handoff=object(),
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=66985.89685096098,
        seven_d_log10_values=SEVEN_D,
        sei_reference_thickness_m=SEI_REFERENCE_M,
        source_state_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "accepted_native_terminal_state",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={"source_member": "DM/DM_1.csv"},
    )


@pytest.fixture
def prior_config():
    return load_config("configs/sbi_0p1c_prior.json")


@pytest.fixture
def condition():
    return EndpointRPTCondition(
        observation_qv=_condition_qv(), native_context=_native_context()
    )


def _candidate(prior_config, candidate_id: int, offset: float = 0.0) -> EndpointSbiCandidate:
    return build_endpoint_sbi_candidate(
        candidate_id, _valid_coordinates(offset), prior_config=prior_config
    )


def _corrected_state() -> SimpleNamespace:
    before = {name: 1.0 + index for index, name in enumerate(NATIVE_INVENTORY_NAMES)}
    after = {name: 2.0 + index for index, name in enumerate(NATIVE_INVENTORY_NAMES)}
    return SimpleNamespace(
        solution=object(),
        inventories_before=before,
        inventories_after=after,
        delta_particle_lithium_mol=1.5,
        state_kind="explicit_endpoint_state_correction",
        provenance={"mapping_name": "fake_endpoint_projection", "source": "test"},
    )


def _step_results():
    return [
        {
            "discharge_capacity_ah": np.linspace(0.0, 1.5, 40),
            "terminal_voltage_v": np.linspace(4.1, 3.0, 40),
        },
        {
            "discharge_capacity_ah": np.linspace(1.5, 3.0, 40),
            "terminal_voltage_v": np.linspace(3.0, 2.5, 40),
        },
    ]


class _Harness:
    """Fake state builder, forward factory and runner; no P2D or PyBaMM solve."""

    def __init__(self):
        self.corrected = _corrected_state()
        self.state_calls = []
        self.forward_calls = []
        self.runner_calls = []
        self.runner_failures = {}

    def state_builder(self, request, *, forward, accessible_fraction, inputs=None, seven_d_role=None):
        self.state_calls.append(
            {
                "request": request,
                "forward": forward,
                "accessible_fraction": accessible_fraction,
                "inputs": inputs,
                "seven_d_role": seven_d_role,
            }
        )
        return self.corrected

    def forward_factory(self, candidate):
        forward = SimpleNamespace(marker=f"forward-{candidate.candidate_id}")
        self.forward_calls.append((candidate.candidate_id, forward))
        return forward

    def runner(self, request):
        self.runner_calls.append(request)
        failure = self.runner_failures.get(request.candidate_id)
        if failure is not None:
            raise failure
        return {"status": "completed", "step_results": _step_results(), "diagnostics": {"fake": True}}


@pytest.fixture
def harness(monkeypatch):
    import identification_11d.endpoint_dataset as dataset_module

    harness = _Harness()
    monkeypatch.setattr(dataset_module, "build_endpoint_corrected_state", harness.state_builder)
    return harness


def _build(condition, candidates, prior_config, harness, **kwargs):
    return build_endpoint_sbi_dataset(
        condition,
        candidates,
        prior_config=prior_config,
        forward_factory=harness.forward_factory,
        runner=harness.runner,
        accessible_fraction=0.9,
        **kwargs,
    )


def test_build_candidate_uses_registered_decoder_and_preserves_all_axes(prior_config):
    coordinates = _valid_coordinates()
    candidate = build_endpoint_sbi_candidate(0, coordinates, prior_config=prior_config)

    assert candidate.candidate_id == 0
    assert candidate.sampling_coordinates_11d == tuple(float(value) for value in coordinates)
    assert set(candidate.physical_parameters_by_name) == {
        item["name"] for item in prior_config["prior"]["parameters"]
    }
    assert candidate.physical_parameters_by_name["eps_s_n"] == pytest.approx(0.6)
    assert candidate.physical_parameters_by_name["theta_p_init"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "coordinates",
    [
        np.zeros(10),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.6, 0.55, 0.7, np.nan]),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.6, 0.55, 0.7, 0.9]),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.9, 0.8, 0.7, 0.2]),
    ],
)
def test_build_candidate_rejects_incomplete_or_out_of_domain_coordinates(coordinates, prior_config):
    with pytest.raises(ValueError):
        build_endpoint_sbi_candidate(0, coordinates, prior_config=prior_config)


def test_native_context_can_be_loaded_from_full_charge_checkpoint(prior_config, harness):
    checkpoint = EndpointCheckpoint(
        native_solution=object(),
        boundary=object(),
        pending_handoff=object(),
        mechanical_lam_increment_mol=0.0,
        model_time_s=100.0,
        seven_d_log10_values=SEVEN_D,
        sei_reference_thickness_m=SEI_REFERENCE_M,
        provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "accepted_native_terminal_state",
            "source_member": "DM/DM_1.csv",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        metadata={"source_member": "DM/DM_1.csv"},
    )
    context = NativeEndpointContext.from_rpt_checkpoint(checkpoint)
    assert context.soc_zero_anchor_discharge_capacity_ah is None
    assert context.seven_d_log10_values == SEVEN_D

    dataset = _build(
        EndpointRPTCondition(observation_qv=_condition_qv(), native_context=context),
        [_candidate(prior_config, 0)],
        prior_config,
        harness,
    )
    assert dataset.candidate_ids.tolist() == [0]
    assert dataset.native_condition["soc_zero_anchor_discharge_capacity_ah"] is None


def test_dataset_conditions_on_fixed_native_state_and_encodes_model_qv(condition, prior_config, harness):
    dataset = _build(condition, [_candidate(prior_config, 0)], prior_config, harness)

    assert len(harness.state_calls) == 1
    state_call = harness.state_calls[0]
    assert state_call["request"].native_context is condition.native_context
    assert state_call["accessible_fraction"] == pytest.approx(0.9)
    assert state_call["forward"].marker == "forward-0"

    assert len(harness.runner_calls) == 1
    runner_request = harness.runner_calls[0]
    assert runner_request.corrected_state is harness.corrected
    assert runner_request.rpt_cycle == 200
    assert runner_request.seven_d_log10_values == SEVEN_D
    assert runner_request.candidate.candidate_id == 0

    assert dataset.observations.shape == (1, 100, 2)
    assert dataset.observations.dtype == np.float32
    assert np.isfinite(dataset.observations).all()
    q = dataset.observations[0, :, 0]
    v = dataset.observations[0, :, 1]
    assert q[0] == 0.0
    np.testing.assert_allclose(q, np.linspace(0.0, 3.0 / 3.5, 100), rtol=0, atol=1e-6)
    assert v[0] == pytest.approx((4.1 - 2.5) / 1.7)
    assert v[-1] == pytest.approx(0.0, abs=1e-6)

    assert dataset.candidate_ids.dtype == np.int64
    assert dataset.sampling_coordinates.shape == (1, 11)
    assert dataset.sampling_coordinates.dtype == np.float64
    assert dataset.physical_parameters.shape == (1, 11)
    assert dataset.condition_features.shape == (1, len(CONDITION_FEATURE_NAMES))
    assert tuple(dataset.condition_feature_names) == CONDITION_FEATURE_NAMES
    assert dataset.flattened_observations().shape == (1, 200)
    assert dataset.flattened_observations().dtype == np.float32

    assert dataset.attempts[0]["candidate_id"] == 0
    assert dataset.attempts[0]["status"] == "completed"
    assert dataset.metadata["parameter_truth_available"] is False
    assert dataset.metadata["posterior_generated"] is False
    assert dataset.metadata["training_started"] is False
    assert dataset.metadata["solver_success_conditioned_dataset"] is True


def test_measured_condition_qv_is_not_used_as_training_observation(condition, prior_config, harness):
    dataset = _build(condition, [_candidate(prior_config, 0)], prior_config, harness)

    np.testing.assert_array_equal(dataset.measured_condition_qv, condition.observation_qv)
    assert not np.array_equal(dataset.observations[0], condition.observation_qv)
    assert dataset.metadata["measured_condition_observation_is_not_training_x"] is True


def test_condition_features_do_not_leak_target_theta(prior_config, harness):
    assert not any("corrected" in name or "delta" in name for name in CONDITION_FEATURE_NAMES)
    assert all(
        f"native_inventory_{name}" in CONDITION_FEATURE_NAMES
        for name in NATIVE_INVENTORY_NAMES
    )


def test_native_condition_retains_fixed_7d_hidden_state_and_source_flags(condition, prior_config, harness):
    dataset = _build(condition, [_candidate(prior_config, 0)], prior_config, harness)

    record = dataset.native_condition
    assert record["cell_id"] == 1
    assert record["rpt_cycle"] == 200
    assert record["source_phase"] == "rpt200_full_charge_after_soc_pulses"
    assert record["source_member"] == "DM/DM_1.csv"
    assert record["seven_d_log10_values"] == list(SEVEN_D)
    assert record["seven_d_role"] == "interval_posterior_mean"
    assert record["accessible_fraction"] == pytest.approx(0.9)
    assert record["source_identity_verified"] is False
    assert record["measured_q0_event_verified"] is False
    assert record["material_volume_porosity_candidate"] is True
    assert record["positive_current_candidate"] is True
    assert set(record["native_inventories_before"]) == set(NATIVE_INVENTORY_NAMES)


def test_failures_are_retained_and_excluded_from_success_only_rows(condition, prior_config, harness, monkeypatch):
    import identification_11d.endpoint_dataset as dataset_module

    def state_builder(request, *, forward, accessible_fraction, inputs=None, seven_d_role=None):
        if request.sampling_coordinates_11d[0] > -12.95:
            raise EndpointStateProjectionInfeasible("fake projection infeasible")
        return harness.corrected

    monkeypatch.setattr(dataset_module, "build_endpoint_corrected_state", state_builder)
    harness.runner_failures[1] = EndpointForwardFailure("fake solver failure")

    dataset = _build(
        condition,
        [_candidate(prior_config, 0), _candidate(prior_config, 1, 0.01), _candidate(prior_config, 2, 0.06)],
        prior_config,
        harness,
    )

    assert dataset.candidate_ids.tolist() == [0]
    statuses = {attempt["candidate_id"]: attempt["status"] for attempt in dataset.attempts}
    assert statuses == {
        0: "completed",
        1: "forward_failed",
        2: "state_mapping_failed",
    }
    assert dataset.metadata["completed_count"] == 1
    assert dataset.metadata["forward_failed_count"] == 1
    assert dataset.metadata["state_mapping_failed_count"] == 1
    assert dataset.metadata["split"]["ready_for_training"] is False


def test_runner_configuration_error_aborts_and_keeps_attempts(condition, prior_config, harness, monkeypatch):
    def bad_runner(request):
        raise ValueError("runner contract violation")

    with pytest.raises(EndpointSbiDatasetError) as error:
        build_endpoint_sbi_dataset(
            condition,
            [_candidate(prior_config, 0)],
            prior_config=prior_config,
            forward_factory=harness.forward_factory,
            runner=bad_runner,
            accessible_fraction=0.9,
        )
    assert error.value.attempts[-1]["status"] == "configuration_error"
    assert "runner contract violation" in error.value.attempts[-1]["error"]


def test_explicit_candidate_physical_values_must_match_registered_decoder(condition, prior_config, harness):
    decoded = _candidate(prior_config, 0)
    physical = dict(decoded.physical_parameters_by_name)
    physical["eps_s_n"] += 1e-3
    invalid = EndpointSbiCandidate(
        candidate_id=0,
        sampling_coordinates_11d=decoded.sampling_coordinates_11d,
        physical_parameters_by_name=physical,
    )
    with pytest.raises(ValueError, match="registered decoder"):
        _build(condition, [invalid], prior_config, harness)


def test_seeded_split_is_deterministic_and_partitions_successful_ids(condition, prior_config, harness):
    candidates = [_candidate(prior_config, index, 0.001 * index) for index in range(10)]

    first = _build(condition, candidates, prior_config, harness, split_seed=7)
    second = _build(condition, candidates, prior_config, harness, split_seed=7)

    np.testing.assert_array_equal(first.train_ids, second.train_ids)
    np.testing.assert_array_equal(first.validation_ids, second.validation_ids)
    assert len(first.train_ids) == 9
    assert len(first.validation_ids) == 1
    assert set(first.train_ids).isdisjoint(set(first.validation_ids))
    assert set(first.train_ids) | set(first.validation_ids) == set(range(10))
    assert first.metadata["split"]["ready_for_training"] is True
    assert set(first.train_rows().tolist()) == set(first.train_ids.tolist())


def test_writer_and_loader_round_trip(condition, prior_config, harness, tmp_path):
    dataset = _build(
        condition,
        [_candidate(prior_config, 0), _candidate(prior_config, 1, 0.01)],
        prior_config,
        harness,
    )
    root = tmp_path / "endpoint_dataset"

    save_endpoint_sbi_dataset(dataset, root)
    loaded = load_endpoint_sbi_dataset(root)

    np.testing.assert_array_equal(loaded.candidate_ids, dataset.candidate_ids)
    np.testing.assert_array_equal(loaded.sampling_coordinates, dataset.sampling_coordinates)
    np.testing.assert_array_equal(loaded.physical_parameters, dataset.physical_parameters)
    np.testing.assert_array_equal(loaded.observations, dataset.observations)
    np.testing.assert_array_equal(loaded.condition_features, dataset.condition_features)
    np.testing.assert_array_equal(loaded.train_ids, dataset.train_ids)
    np.testing.assert_array_equal(loaded.validation_ids, dataset.validation_ids)
    np.testing.assert_array_equal(loaded.measured_condition_qv, dataset.measured_condition_qv)
    assert loaded.native_condition["seven_d_log10_values"] == list(SEVEN_D)
    assert loaded.metadata["status"] == dataset.metadata["status"]

    with pytest.raises(FileExistsError):
        save_endpoint_sbi_dataset(dataset, root)


def test_progress_ledger_survives_unhandled_process_termination(tmp_path):
    import os
    import subprocess

    project_root = Path(__file__).resolve().parents[1]
    output_root = tmp_path / "abrupt_dataset"
    code = """
import os
import sys
from pathlib import Path
from identification_11d.endpoint_dataset import EndpointSbiCandidate, EndpointSbiProgressLedger

ledger = EndpointSbiProgressLedger(Path(sys.argv[1]))
candidate = EndpointSbiCandidate(
    candidate_id=4,
    sampling_coordinates_11d=(0.0,) * 11,
    physical_parameters_by_name={f"p{i}": float(i + 1) for i in range(11)},
)
ledger.candidate_started(candidate, parameter_names=tuple(f"p{i}" for i in range(11)))
os._exit(139)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{project_root / 'src'}:{project_root}"
    result = subprocess.run(
        ["/home/zxsun/miniconda3/envs/pp/bin/python", "-c", code, str(output_root)],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == 139
    attempts_path = output_root.with_name("abrupt_dataset.progress") / "attempts.jsonl"
    rows = [json.loads(line) for line in attempts_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["event"] == "candidate_started"
    assert rows[-1]["candidate_id"] == 4
    assert not any(row["event"] == "candidate_terminal" for row in rows)
    assert not (attempts_path.parent / "failure_report.json").exists()


def test_dataset_builder_journals_every_terminal_and_cleans_only_after_verified_publish(
    condition, prior_config, harness, monkeypatch, tmp_path
):
    import identification_11d.endpoint_dataset as dataset_module

    def state_builder(request, *, forward, accessible_fraction, inputs=None, seven_d_role=None):
        if forward.marker == "forward-2":
            raise EndpointStateProjectionInfeasible("stub mapping failure")
        return harness.corrected

    monkeypatch.setattr(dataset_module, "build_endpoint_corrected_state", state_builder)
    harness.runner_failures[1] = EndpointForwardFailure("stub solver failure")
    semantics = "accepted_handoff_then_particle_projection"
    harness.corrected.provenance["initialization_semantics"] = semantics

    def runner(request):
        result = harness.runner(request)
        result["initialization_semantics"] = semantics
        result["diagnostics"]["initialization_semantics"] = semantics
        return result

    output_root = tmp_path / "endpoint_dataset"
    ledger = EndpointSbiProgressLedger(output_root)
    candidates = [
        _candidate(prior_config, 0),
        _candidate(prior_config, 1, 0.01),
        _candidate(prior_config, 2, 0.06),
    ]

    dataset = build_endpoint_sbi_dataset(
        condition,
        candidates,
        prior_config=prior_config,
        forward_factory=harness.forward_factory,
        runner=runner,
        accessible_fraction=0.9,
        progress_ledger=ledger,
    )
    progress_rows = [
        json.loads(line)
        for line in ledger.attempts_path.read_text(encoding="utf-8").splitlines()
    ]
    terminals = [row for row in progress_rows if row["event"] == "candidate_terminal"]
    assert [row["status"] for row in terminals] == [
        "completed", "forward_failed", "state_mapping_failed"
    ]
    assert terminals[0]["training_row"]["observation_qv_shape"] == [100, 2]
    assert terminals[0]["training_row"]["sampling_coordinates_11d"] == list(
        candidates[0].sampling_coordinates_11d
    )
    assert terminals[0]["training_row"]["diagnostics"]["initialization_semantics"] == semantics
    assert terminals[0]["training_row"]["diagnostics"]["corrected_state"][
        "initialization_semantics"
    ] == semantics
    assert any(
        value is None for value in terminals[0]["training_row"]["condition_features"]
    )
    assert "stub solver failure" in terminals[1]["attempt"]["traceback"]
    assert terminals[1]["attempt"]["initialization_semantics"] == semantics
    assert dataset.metadata["initialization_semantics"] == semantics

    save_endpoint_sbi_dataset(dataset, output_root)
    (output_root / "smoke_summary.json").write_text(
        json.dumps({
            "status": "completed",
            "candidate_count_generated": len(candidates),
            "success_count": dataset.success_count,
            "metadata": dict(dataset.metadata),
        }),
        encoding="utf-8",
    )
    assert json.loads((output_root / "manifest.json").read_text())[
        "initialization_semantics"
    ] == semantics
    assert json.loads((output_root / "smoke_summary.json").read_text())["metadata"][
        "initialization_semantics"
    ] == semantics
    ledger.publish_verified(expected_candidate_count=len(candidates))

    assert output_root.is_dir()
    assert not output_root.with_name("endpoint_dataset.progress").exists()


def test_forward_failure_persists_actual_handoff_t0_and_runner_detail(condition, prior_config, harness, tmp_path):
    accepted_handoff = {
        "source_fraction": 0.91,
        "target_fraction": 0.9,
        "target_liquid_lithium_mol": 3.2,
        "target_pore_volume_m3": 4.1e-6,
    }
    source_to_handoff_delta = {"electrolyte_lithium_mol": -1.2e-8}
    candidate_projection_delta = {"negative_particles_mol": 2.3e-8}
    domain_initialisation = {"source_state_audit": {"accessible_fraction": 0.91}}
    harness.corrected.provenance.update({
        "domain_initialisation": domain_initialisation,
        "accepted_handoff": accepted_handoff,
        "source_to_handoff_delta": source_to_handoff_delta,
        "candidate_projection_delta": candidate_projection_delta,
    })
    failure_detail = {
        "coupled_status": "cycle_boundary_rejected",
        "accepted_for_continuation": False,
        "boundary_update": {
            "rejection_reasons": ["stub inventory mismatch"],
            "residuals": {"electrolyte_lithium_mol": None},
        },
        "dryout_observables": {"physical_state_valid": True, "pore_volume_m3": [4.1e-6, 4.0e-6]},
        "step_event_summary": [
            {"expected": {"phase": "CC"}, "step_result": {"event_completed": True}},
            {"expected": {"phase": "CV"}, "step_result": {"event_completed": True}},
        ],
    }

    def fail_at_boundary(request):
        raise EndpointForwardFailure(
            "stub coupled boundary rejection", failure_detail=failure_detail
        )

    ledger = EndpointSbiProgressLedger(tmp_path / "failed_endpoint")
    with pytest.raises(EndpointSbiDatasetError) as raised:
        build_endpoint_sbi_dataset(
            condition,
            [_candidate(prior_config, 0)],
            prior_config=prior_config,
            forward_factory=harness.forward_factory,
            runner=fail_at_boundary,
            accessible_fraction=0.9,
            progress_ledger=ledger,
        )

    attempt = raised.value.attempts[0]
    assert attempt["status"] == "forward_failed"
    assert attempt["error"] == "stub coupled boundary rejection"
    assert attempt["failure_detail"] == failure_detail
    t0 = attempt["corrected_state_t0_summary"]
    assert t0["domain_initialisation"] == domain_initialisation
    assert t0["accepted_handoff"] == accepted_handoff
    assert t0["source_to_handoff_delta"] == source_to_handoff_delta
    assert t0["candidate_projection_delta"] == candidate_projection_delta

    ledger.record_failure(
        raised.value,
        traceback_text="stub dataset traceback",
        attempts=raised.value.attempts,
    )
    ledger.close()
    progress_root = ledger.progress_root
    events = [
        json.loads(line)
        for line in (progress_root / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    terminal = next(row for row in events if row["event"] == "candidate_terminal")
    assert terminal["status"] == "forward_failed"
    assert terminal["attempt"]["failure_detail"] == failure_detail
    assert terminal["attempt"]["corrected_state_t0_summary"]["accepted_handoff"] == accepted_handoff


def test_cli_records_zero_success_failure_before_reraising(monkeypatch, prior_config, tmp_path):
    import sys

    output_root = tmp_path / "endpoint_dataset"
    candidate = _candidate(prior_config, 0)
    attempt = {
        "candidate_id": 0,
        "status": "forward_failed",
        "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
        "error": "stub solver failure",
        "traceback": "Traceback (most recent call last):\\nRuntimeError: stub solver failure\\n",
    }

    def fail_without_success(args, *, progress_ledger):
        progress_ledger.candidate_started(
            candidate, parameter_names=tuple(f"theta_{index}" for index in range(11))
        )
        progress_ledger.candidate_terminal(
            attempt, parameter_names=tuple(f"theta_{index}" for index in range(11))
        )
        raise EndpointSbiDatasetError(
            "no endpoint SBI candidate completed; no training dataset exists",
            attempts=[attempt],
        )

    monkeypatch.setattr(endpoint_dataset_cli, "_run_dataset", fail_without_success)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_sbi_dataset.py",
            "--checkpoint", str(tmp_path / "checkpoint.json"),
            "--output-dir", str(output_root),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
        ],
    )

    with pytest.raises(EndpointSbiDatasetError, match="no endpoint SBI candidate completed"):
        endpoint_dataset_cli.main()

    progress_root = output_root.with_name("endpoint_dataset.progress")
    report = json.loads((progress_root / "failure_report.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (progress_root / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert report["completed_count"] == 0
    assert report["initialization_semantics"] is None
    assert report["terminal_status_counts"] == {"forward_failed": 1}
    assert events[-1]["event"] == "run_failed"
    assert not output_root.exists()


def test_cli_records_pre_candidate_configuration_failure(monkeypatch, tmp_path):
    import sys

    output_root = tmp_path / "endpoint_dataset"

    def fail_configuration(args, *, progress_ledger):
        raise ValueError("stub input configuration failure")

    monkeypatch.setattr(endpoint_dataset_cli, "_run_dataset", fail_configuration)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_sbi_dataset.py",
            "--checkpoint", str(tmp_path / "checkpoint.json"),
            "--output-dir", str(output_root),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
        ],
    )

    with pytest.raises(ValueError, match="stub input configuration failure"):
        endpoint_dataset_cli.main()

    progress_root = output_root.with_name("endpoint_dataset.progress")
    report = json.loads((progress_root / "failure_report.json").read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (progress_root / "attempts.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert report["exception_type"] == "ValueError"
    assert report["candidate_started_count"] == 0
    assert report["candidate_terminal_count"] == 0
    assert report["initialization_semantics"] is None
    assert events[-1]["event"] == "run_failed"


def test_cli_dry_run_does_not_create_progress(monkeypatch, tmp_path):
    import sys

    output_root = tmp_path / "endpoint_dataset"
    seen = []

    def dry_run(args, *, progress_ledger):
        seen.append(progress_ledger)
        return 0

    monkeypatch.setattr(endpoint_dataset_cli, "_run_dataset", dry_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_sbi_dataset.py",
            "--checkpoint", str(tmp_path / "checkpoint.json"),
            "--checkpoint", str(tmp_path / "checkpoint.json"),
            "--output-dir", str(output_root),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
            "--dry-run",
        ],
    )

    assert endpoint_dataset_cli.main() == 0
    assert seen == [None]
    assert not output_root.exists()
    assert not output_root.with_name("endpoint_dataset.progress").exists()


@pytest.mark.parametrize("existing_kind", ["output", "progress"])
def test_cli_rejects_duplicate_output_before_running(monkeypatch, tmp_path, existing_kind):
    import sys

    output_root = tmp_path / "endpoint_dataset"
    existing_path = (
        output_root
        if existing_kind == "output"
        else output_root.with_name("endpoint_dataset.progress")
    )
    existing_path.mkdir()
    monkeypatch.setattr(
        endpoint_dataset_cli,
        "_run_dataset",
        lambda args, *, progress_ledger: pytest.fail("existing output reached dataset runner"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_sbi_dataset.py",
            "--checkpoint", str(tmp_path / "checkpoint.json"),
            "--output-dir", str(output_root),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
        ],
    )

    expected_error = (
        "refusing existing endpoint SBI dataset output"
        if existing_kind == "output"
        else "refusing existing endpoint SBI progress"
    )
    with pytest.raises(FileExistsError, match=expected_error):
        endpoint_dataset_cli.main()


def test_crash_recovery_closes_abrupt_sigsegv_start_and_finishes_remaining_candidates(
    condition, prior_config, harness, monkeypatch, tmp_path
):
    import os
    import subprocess
    import sys

    project_root = Path(__file__).resolve().parents[1]
    output_root = tmp_path / "crashed_pool"
    candidates = [_candidate(prior_config, index, 0.002 * index) for index in range(4)]

    # Phase 1: child process completes 0..1, starts candidate 2, and terminates via os._exit(139) (SIGSEGV).
    coords_json = json.dumps([list(c.sampling_coordinates_11d) for c in candidates])
    code = """
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from identification_11d.endpoint_sbi import EndpointRPTCondition
import identification_11d.endpoint_dataset as ds
from data_processing.mj1_raw_qv import load_config
from cccv_simulation.endpoint_state import EndpointCheckpoint, NativeEndpointContext

output_root = Path(sys.argv[1])
coords_list = json.loads(sys.argv[2])
prior_config = load_config("configs/sbi_0p1c_prior.json")
candidates = [ds.build_endpoint_sbi_candidate(i, c, prior_config=prior_config) for i, c in enumerate(coords_list)]
seven_d = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
context = NativeEndpointContext(
    cell_id=22,
    rpt_cycle=200,
    source_phase="rpt200_full_charge_after_soc_pulses",
    source_status="accepted_native_terminal_state",
    source_member="DM/DM_22.csv",
    native_solution=object(),
    boundary=object(),
    mechanical_lam_increment_mol=0.0,
    pending_handoff=object(),
    soc_zero_anchor_discharge_capacity_ah=None,
    model_time_s=1000.0,
    seven_d_log10_values=seven_d,
    sei_reference_thickness_m=4.867e-9,
    source_state_provenance={
        "cell_id": 22, "rpt_cycle": 200,
        "completed_event": "rpt200_full_charge_after_soc_pulses",
        "state_kind": "accepted_native_terminal_state",
        "material_volume_porosity_candidate": True,
        "positive_current_candidate": True,
    },
    source_input_metadata={"source_member": "DM/DM_22.csv"},
)
qv = np.column_stack((np.linspace(0.0, 0.9, 100, dtype=np.float32), np.linspace(1.0, 0.0, 100, dtype=np.float32)))
cond = EndpointRPTCondition(observation_qv=qv, native_context=context)
before = {name: 1.0 + i for i, name in enumerate(ds.NATIVE_INVENTORY_NAMES)}
after = {name: 2.0 + i for i, name in enumerate(ds.NATIVE_INVENTORY_NAMES)}
corrected = SimpleNamespace(
    solution=object(),
    inventories_before=before,
    inventories_after=after,
    delta_particle_lithium_mol=0.0,
    state_kind="explicit_endpoint_state_correction",
    provenance={
        "mapping_name": "fake", "source": "test",
        "initialization_semantics": "accepted_handoff_then_particle_projection",
    },
)
ds.build_endpoint_corrected_state = lambda *a, **kw: corrected
def runner(req):
    if req.candidate_id == 2:
        os._exit(139)
    return {
        "status": "completed",
        "initialization_semantics": "accepted_handoff_then_particle_projection",
        "step_results": [
            {"discharge_capacity_ah": np.linspace(0.0, 1.5, 40), "terminal_voltage_v": np.linspace(4.1, 3.0, 40)},
            {"discharge_capacity_ah": np.linspace(1.5, 3.0, 40), "terminal_voltage_v": np.linspace(3.0, 2.5, 40)},
        ],
        "diagnostics": {"initialization_semantics": "accepted_handoff_then_particle_projection"},
    }
ledger = ds.EndpointSbiProgressLedger(output_root)
ds.build_endpoint_sbi_dataset(
    cond,
    candidates,
    prior_config=prior_config,
    forward_factory=lambda c: SimpleNamespace(marker=f"forward-{c.candidate_id}"),
    runner=runner,
    accessible_fraction=0.9,
    progress_ledger=ledger,
)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{project_root / 'src'}:{project_root}"
    proc = subprocess.run(
        [sys.executable, "-c", code, str(output_root), coords_json],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 139

    # Without crash-recovery flag/constructor, existing progress must still be refused.
    with pytest.raises(FileExistsError, match="refusing existing endpoint SBI progress"):
        EndpointSbiProgressLedger(output_root)

    # Phase 2: recover crashed ledger, close candidate 2 as forward_failed, and execute only candidate 3.
    semantics = "accepted_handoff_then_particle_projection"
    harness.corrected.provenance["initialization_semantics"] = semantics
    executed_ids = []

    def resume_forward_factory(cand):
        executed_ids.append(cand.candidate_id)
        return harness.forward_factory(cand)

    def resume_runner(request):
        res = harness.runner(request)
        res["initialization_semantics"] = semantics
        res["diagnostics"]["initialization_semantics"] = semantics
        return res

    # Reconstruct matching 4-candidate condition with the same native_context inventories and semantics.
    resumed_context = NativeEndpointContext(
        cell_id=22,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="accepted_native_terminal_state",
        source_member="DM/DM_22.csv",
        native_solution=object(),
        boundary=object(),
        mechanical_lam_increment_mol=0.0,
        pending_handoff=object(),
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=1000.0,
        seven_d_log10_values=SEVEN_D,
        sei_reference_thickness_m=SEI_REFERENCE_M,
        source_state_provenance={
            "cell_id": 22,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "accepted_native_terminal_state",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={"source_member": "DM/DM_22.csv"},
    )
    resumed_condition = EndpointRPTCondition(
        observation_qv=_condition_qv(), native_context=resumed_context
    )

    recovered_ledger = EndpointSbiProgressLedger.open_for_crash_recovery(output_root)
    assert recovered_ledger._terminal_statuses == {
        0: "completed",
        1: "completed",
        2: "forward_failed",
    }

    dataset = build_endpoint_sbi_dataset(
        resumed_condition,
        candidates,
        prior_config=prior_config,
        forward_factory=resume_forward_factory,
        runner=resume_runner,
        accessible_fraction=0.9,
        progress_ledger=recovered_ledger,
    )

    assert executed_ids == [3]
    assert dataset.candidate_ids.tolist() == [0, 1, 3]
    assert [attempt["status"] for attempt in dataset.attempts] == [
        "completed",
        "completed",
        "forward_failed",
        "completed",
    ]
    assert "SIGSEGV" in dataset.attempts[2]["error"]
    assert dataset.metadata["completed_count"] == 3
    assert dataset.metadata["forward_failed_count"] == 1
    assert dataset.metadata["initialization_semantics"] == semantics

    save_endpoint_sbi_dataset(dataset, output_root)
    (output_root / "smoke_summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "candidate_count_generated": len(candidates),
                "success_count": dataset.success_count,
                "metadata": dict(dataset.metadata),
            }
        ),
        encoding="utf-8",
    )
    recovered_ledger.publish_verified(expected_candidate_count=4)
    assert output_root.is_dir()
    assert not output_root.with_name("crashed_pool.progress").exists()


def test_open_for_crash_recovery_refuses_failure_report_or_run_failed_event(tmp_path):
    report_pool = tmp_path / "failed_report_pool"
    report_ledger = EndpointSbiProgressLedger(report_pool)
    report_ledger.record_failure(RuntimeError("boom"), traceback_text="tb", attempts=())
    report_ledger.close()
    assert report_pool.with_name("failed_report_pool.progress").joinpath("failure_report.json").is_file()

    with pytest.raises(RuntimeError):
        EndpointSbiProgressLedger.open_for_crash_recovery(report_pool)

    event_pool = tmp_path / "run_failed_event_pool"
    event_ledger = EndpointSbiProgressLedger(event_pool)
    event_ledger.record_failure(RuntimeError("boom"), traceback_text="tb", attempts=())
    event_ledger.close()
    event_pool.with_name("run_failed_event_pool.progress").joinpath("failure_report.json").unlink()

    with pytest.raises(RuntimeError):
        EndpointSbiProgressLedger.open_for_crash_recovery(event_pool)


def test_cli_recover_crashed_progress_uses_open_for_crash_recovery(
    prior_config, monkeypatch, tmp_path
):
    import sys
    import scripts.joule_mj1_endpoint_sbi_dataset as endpoint_dataset_cli

    output_dir = tmp_path / "cli_crash_pool"
    seed_ledger = EndpointSbiProgressLedger(output_dir)
    parameter_names = tuple(p["name"] for p in prior_config["prior"]["parameters"])
    seed_ledger.candidate_started(
        _candidate(prior_config, 0, 0.0), parameter_names=parameter_names
    )
    seed_ledger.close()

    orig_init = EndpointSbiProgressLedger.__init__
    orig_open_recovery = EndpointSbiProgressLedger.open_for_crash_recovery
    init_calls = []
    recovery_calls = []

    def tracked_init(self, out_root, *args, **kwargs):
        init_calls.append(Path(out_root).resolve())
        return orig_init(self, out_root, *args, **kwargs)

    @classmethod
    def tracked_open_recovery(cls, out_root, *args, **kwargs):
        recovery_calls.append(Path(out_root).resolve())
        return orig_open_recovery.__func__(cls, out_root, *args, **kwargs)

    captured = {}

    def fake_run_dataset(args, *, progress_ledger):
        captured["recover_flag"] = args.recover_crashed_progress
        captured["ledger"] = progress_ledger
        return 0

    monkeypatch.setattr(EndpointSbiProgressLedger, "__init__", tracked_init)
    monkeypatch.setattr(
        EndpointSbiProgressLedger, "open_for_crash_recovery", tracked_open_recovery
    )
    monkeypatch.setattr(endpoint_dataset_cli, "_run_dataset", fake_run_dataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_sbi_dataset.py",
            "--checkpoint",
            str(tmp_path / "checkpoint.json"),
            "--output-dir",
            str(output_dir),
            "--data-root",
            str(tmp_path / "data"),
            "--results-root",
            str(tmp_path / "results"),
            "--recover-crashed-progress",
        ],
    )

    rc = endpoint_dataset_cli.main()
    assert rc == 0
    assert captured["recover_flag"] is True
    assert isinstance(captured["ledger"], EndpointSbiProgressLedger)
    assert recovery_calls == [output_dir.resolve()]
    assert init_calls == []


def test_multi_rpt_candidate_inputs_and_shared_task_resolution_and_provenance(
    prior_config, condition, harness, tmp_path
):
    from dataclasses import replace
    import scripts.joule_mj1_endpoint_sbi_dataset as dataset_cli

    # 1) build_endpoint_sbi_dataset records dynamic observation_source per rpt_cycle
    ctx_300 = replace(
        condition.native_context,
        cell_id=8,
        rpt_cycle=300,
        source_phase="rpt300_full_charge_after_soc_pulses",
    )
    cond_300 = EndpointRPTCondition(
        observation_qv=condition.observation_qv, native_context=ctx_300
    )
    cands = [_candidate(prior_config, 0, 0.0), _candidate(prior_config, 1, 0.05)]
    ds_300 = _build(cond_300, cands, prior_config, harness, rpt_cycle=300)
    assert ds_300.metadata["observation_source"] == "caller_injected_RPT300_0.1C_CC_CV_model_forward"

    # 2) _endpoint_candidate_inputs accepts RPT300/RPT400 alongside RPT200
    data_dir = tmp_path / "data"
    obs_path = data_dir / "LG_MJ1/observations/cell_8/rpt_300/observation_qv.npy"
    obs_path.parent.mkdir(parents=True)
    expected_qv = _condition_qv()
    np.save(obs_path, expected_qv)
    fake_validation = SimpleNamespace(
        _observed_qv=lambda root, *, cell_id, rpt_cycle: np.load(
            Path(root) / f"LG_MJ1/observations/cell_{cell_id}/rpt_{rpt_cycle}/observation_qv.npy"
        )
    )
    cand_spec = {
        "cell_id": 8,
        "end_rpt_cycle": 300,
        "theta_log10": list(SEVEN_D),
        "candidate_role": "posterior_validation_draw",
    }
    ckpt_meta = {
        "cell_id": 8,
        "rpt_cycle": 300,
        "seven_d_log10_values": SEVEN_D,
    }
    obs, seven_d, role, rpt = dataset_cli._endpoint_candidate_inputs(
        fake_validation, data_dir, cand_spec, ctx_300, ckpt_meta
    )
    np.testing.assert_array_equal(obs, expected_qv)
    assert seven_d == SEVEN_D
    assert role == "posterior_validation_draw"
    assert rpt == 300

    # 3) _resolve_shared_endpoint_task supports multi-RPT seed policy
    multi_cfg = {
        "scope": {
            "target_rpt_cycles": [200, 300, 400],
            "attempts_per_endpoint": 1000,
            "sampling_mode": "registered_p_phys",
            "candidate_seed_policy": "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)",
            "fixed_attempts_no_retry_or_replacement": True,
        },
        "source_contracts": {"source_11d_interval_index": "results/7d-interval-campaign/index.json"},
        "cell_groups": {"train": [8], "validation": [], "test": []},
        "cell_endpoints": [
            {
                "cell_id": 8,
                "group": "train",
                "protocol_code": "DMMHD",
                "protocol_history": "DMMHD",
                "source_11d_role": "posterior_summary_mean",
                "source_rpt_cycle": src_rpt,
                "target_rpt_cycle": tgt_rpt,
                "source_7d_role": "posterior_validation_draw",
                "source_7d_draw_index": 0,
                "source_7d_spec_path": f"results/spec_{src_rpt}_{tgt_rpt}.json",
            }
            for src_rpt, tgt_rpt in ((100, 200), (200, 300), (300, 400))
        ],
    }
    cfg_path = tmp_path / "multi_shared.json"
    cfg_path.write_text(json.dumps(multi_cfg), encoding="utf-8")
    ep200 = dataset_cli._resolve_shared_endpoint_task(cfg_path, 0, project_root=tmp_path)
    ep300 = dataset_cli._resolve_shared_endpoint_task(cfg_path, 1, project_root=tmp_path)
    ep400 = dataset_cli._resolve_shared_endpoint_task(cfg_path, 2, project_root=tmp_path)
    assert ep200["prior_seed"] == 1008 and ep200["rpt_cycle"] == 200
    assert ep300["prior_seed"] == 101008 and ep300["rpt_cycle"] == 300
    assert ep400["prior_seed"] == 201008 and ep400["rpt_cycle"] == 400
