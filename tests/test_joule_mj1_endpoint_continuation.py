"""Unit tests for mapping adopted 11D/7D coordinates into CCCV candidates."""

from types import SimpleNamespace

import pytest

from cccv_simulation.endpoint_continuation import prepare_endpoint_targets


def test_prepare_endpoint_targets_builds_one_candidate_and_forward():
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

    target = prepare_endpoint_targets(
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
    target = prepare_endpoint_targets(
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


def test_prepare_endpoint_targets_rejects_a_wrong_seven_d_length():

    with pytest.raises(ValueError, match="seven"):
        prepare_endpoint_targets(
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
