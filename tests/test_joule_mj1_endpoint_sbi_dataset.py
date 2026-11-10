from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from calibration.joule_mj1_endpoint_sbi import EndpointRPTCondition
from calibration.joule_mj1_endpoint_sbi_dataset import (
    CONDITION_FEATURE_NAMES,
    NATIVE_INVENTORY_NAMES,
    EndpointForwardFailure,
    EndpointSbiCandidate,
    EndpointSbiDatasetError,
    build_endpoint_sbi_candidate,
    build_endpoint_sbi_dataset,
    load_endpoint_sbi_dataset,
    save_endpoint_sbi_dataset,
)
from calibration.sbi_0p1c_observation import load_config
from degradation.joule_mj1_endpoint_state import (
    EndpointCheckpoint,
    EndpointStateProjectionInfeasible,
    NativeEndpointContext,
)


SEVEN_D = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
SEI_REFERENCE_M = 4.867e-9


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
    import calibration.joule_mj1_endpoint_sbi_dataset as dataset_module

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
    import calibration.joule_mj1_endpoint_sbi_dataset as dataset_module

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
