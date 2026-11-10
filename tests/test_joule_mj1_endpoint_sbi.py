from __future__ import annotations

from types import ModuleType, SimpleNamespace
import sys

import numpy as np
import pytest

from calibration.joule_mj1_endpoint_sbi import (
    EndpointRPTCondition,
    decode_endpoint_11d_candidate,
    build_endpoint_state_mapping_request,
)
from calibration.sbi_0p1c_observation import load_config


@pytest.fixture
def prior_config():
    return load_config("configs/sbi_0p1c_prior.json")


@pytest.fixture
def native_context():
    return SimpleNamespace(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt_full_discharge_terminal",
        source_member="DM/DM_1.csv",
        native_solution=object(),
        boundary=object(),
        mechanical_lam_increment_mol=0.0,
        pending_handoff=object(),
        soc_zero_anchor_discharge_capacity_ah=2.0,
        model_time_s=1000.0,
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        sei_reference_thickness_m=4.867e-9,
        source_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "source_member": "DM/DM_1.csv",
            "source_phase": "rpt_full_discharge_terminal",
        },
        source_inputs={"Joule MJ1 accessible electrode domain fraction": 0.9},
    )


def _valid_model_coordinates():
    return np.asarray(
        [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
        dtype=np.float64,
    )


def _qv():
    q = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    v = np.linspace(1.0, 0.0, 100, dtype=np.float32)
    return np.column_stack((q, v)).astype(np.float32)


def test_endpoint_condition_copies_registered_encoded_observation(native_context):
    observed = _qv()
    condition = EndpointRPTCondition(
        observation_qv=observed,
        native_context=native_context,
    )
    observed[:] = -5.0

    assert condition.observation_qv.shape == (100, 2)
    assert condition.observation_qv.dtype == np.float32
    assert not condition.observation_qv.flags.writeable
    assert condition.observation_qv[0, 0] == 0.0
    assert condition.observation_qv[-1, 0] == pytest.approx(0.9)
    assert condition.observation_channels == ("Q_Ah/3.5", "(V_V-2.5)/1.7")
    assert condition.native_context is native_context


def test_endpoint_condition_does_not_clip_encoded_voltage(native_context):
    observed = _qv()
    observed[0, 1] = -0.25
    observed[-1, 1] = 1.25

    condition = EndpointRPTCondition(
        observation_qv=observed,
        native_context=native_context,
    )

    assert condition.observation_qv[0, 1] == -0.25
    assert condition.observation_qv[-1, 1] == 1.25


@pytest.mark.parametrize(
    "observation",
    [
        np.zeros((99, 2), dtype=np.float32),
        np.zeros((100, 2), dtype=np.float64),
        np.full((100, 2), np.nan, dtype=np.float32),
        np.column_stack((np.linspace(0.01, 0.9, 100), np.zeros(100))).astype(np.float32),
    ],
)
def test_endpoint_condition_rejects_nonregistered_qv(observation, native_context):
    with pytest.raises(ValueError):
        EndpointRPTCondition(
            observation_qv=observation,
            native_context=native_context,
        )


def test_endpoint_condition_requires_native_source_identity(native_context):
    invalid = SimpleNamespace(**vars(native_context))
    invalid.source_phase = ""
    with pytest.raises(ValueError, match="cell/RPT and source phase"):
        EndpointRPTCondition(
            observation_qv=_qv(),
            native_context=invalid,
        )


def test_full_eleven_dimensional_decode_preserves_registered_axis_order(prior_config):
    coordinates = _valid_model_coordinates()
    original = coordinates.copy()

    candidate = decode_endpoint_11d_candidate(coordinates, prior_config=prior_config)

    expected_names = tuple(
        parameter["name"] for parameter in prior_config["prior"]["parameters"]
    )
    assert candidate.parameter_names == expected_names
    assert len(candidate.sampling_coordinates_11d) == 11
    assert len(candidate.physical_parameters_by_name) == 11
    assert tuple(candidate.physical_parameters_by_name) == expected_names
    np.testing.assert_array_equal(candidate.sampling_coordinates_11d, original)
    np.testing.assert_array_equal(coordinates, original)
    for index, name in enumerate(expected_names):
        changed = original.copy()
        changed[index] += 1e-4
        decoded = decode_endpoint_11d_candidate(changed, prior_config=prior_config)
        assert decoded.physical_parameters_by_name[name] != candidate.physical_parameters_by_name[name]
    assert candidate.physical_parameters_by_name["eps_s_n"] == pytest.approx(0.6)
    assert candidate.physical_parameters_by_name["eps_s_p"] == pytest.approx(0.55)
    assert candidate.physical_parameters_by_name["theta_n_init"] == pytest.approx(0.7)
    assert candidate.physical_parameters_by_name["theta_p_init"] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "coordinates",
    [
        np.zeros(10, dtype=np.float64),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.6, 0.55, 0.7, np.nan]),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.6, 0.55, 0.7, 0.9]),
        np.asarray([-13, -13, -5, -5, 2, 1.5, -3, 0.6, 0.55, 0.873, 0.0]),
    ],
)
def test_endpoint_candidate_checks_full_coordinate_and_joint_domain(coordinates, prior_config):
    with pytest.raises(ValueError):
        decode_endpoint_11d_candidate(coordinates, prior_config=prior_config)


def test_mapping_request_carries_all_axes_context_and_condition_without_mapping(
    monkeypatch, prior_config, native_context
):
    class RequestCapture:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    endpoint_state = ModuleType("degradation.joule_mj1_endpoint_state")
    endpoint_state.EndpointStateMappingRequest = RequestCapture
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_endpoint_state", endpoint_state)

    condition = EndpointRPTCondition(
        observation_qv=_qv(),
        native_context=native_context,
    )
    coordinates = _valid_model_coordinates()
    request = build_endpoint_state_mapping_request(
        condition, coordinates, prior_config=prior_config
    )

    assert request.native_context is native_context
    assert request.observation_qv.shape == (100, 2)
    assert request.observation_qv.dtype == np.float32
    assert request.observation_qv.flags.writeable is False
    assert request.sampling_parameter_names == tuple(
        item["name"] for item in prior_config["prior"]["parameters"]
    )
    assert request.sampling_coordinates_11d == tuple(coordinates)
    assert len(request.physical_parameters_by_name) == 11
    assert request.physical_parameters_by_name["eps_s_n"] == pytest.approx(0.6)
    assert request.physical_parameters_by_name["theta_p_init"] == pytest.approx(0.2)
    assert native_context.seven_d_log10_values == (
        -18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0
    )
    assert native_context.model_time_s == 1000.0


def test_real_endpoint_state_request_type_receives_complete_candidate_and_context(prior_config):
    endpoint_state = pytest.importorskip("degradation.joule_mj1_endpoint_state")
    context = endpoint_state.NativeEndpointContext(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt_full_discharge_terminal",
        source_status="accepted_native_terminal_state",
        source_member="DM/DM_1.csv",
        native_solution=object(),
        boundary=object(),
        mechanical_lam_increment_mol=0.0,
        pending_handoff=object(),
        soc_zero_anchor_discharge_capacity_ah=2.0,
        model_time_s=1000.0,
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        sei_reference_thickness_m=4.867e-9,
        source_state_provenance={"cell_id": 1, "rpt_cycle": 200},
        source_input_metadata={"source_member": "DM/DM_1.csv"},
    )
    condition = EndpointRPTCondition(observation_qv=_qv(), native_context=context)

    request = build_endpoint_state_mapping_request(
        condition,
        _valid_model_coordinates(),
        prior_config=prior_config,
    )

    assert isinstance(request, endpoint_state.EndpointStateMappingRequest)
    assert request.native_context is context
    assert request.sampling_parameter_names == tuple(
        entry["name"] for entry in prior_config["prior"]["parameters"]
    )
    assert request.sampling_coordinates_11d == tuple(_valid_model_coordinates())
    assert set(request.physical_parameters_by_name) == set(request.sampling_parameter_names)
    assert request.observation_qv.dtype == np.float32
    assert request.observation_qv.flags.writeable is False
