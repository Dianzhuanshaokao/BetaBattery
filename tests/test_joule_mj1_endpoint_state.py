from __future__ import annotations

import numpy as np
import pytest

from degradation.joule_mj1_endpoint_state import (
    EndpointStateMappingRequest,
    EndpointStateMappingResult,
    EndpointStateMappingUnavailable,
    NativeEndpointContext,
    apply_endpoint_state_mapping,
    project_particle_fields,
)


PARAMETER_NAMES = tuple(f"coordinate_{index}" for index in range(11))


class FakeEngine:
    """State carrier fixture only; it does not model a battery."""

    def __init__(self):
        self._prepared = True
        self._state = object()
        self.boundary = object()
        self.mechanical_lam_increment_mol = 2.5e-7
        self._pending_handoff = object()
        self._zero_anchor_discharge_capacity_ah = 2.1
        self._model_time_s = 12345.0
        self.log10_7d_parameters = (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
        self.parameter_values = {"Initial SEI thickness [m]": 4.8e-9}
        self.input_source = {
            "cell_id": 1,
            "rpt_cycle": 100,
            "eleven_d_draw_index": 0,
            "seven_d_role": "posterior_validation_draw",
        }
        self._state_provenance = {
            "cell_id": 1,
            "rpt_cycle": 100,
            "phase": "rpt100_full_discharge_terminal",
            "completed_event": "rpt100_0p1c_discharge_complete",
            "state_kind": "pybamm_solution",
            "source": "fixture source metadata",
        }


def make_request(context=None, *, qv=None):
    context = NativeEndpointContext.from_engine(FakeEngine()) if context is None else context
    qv = np.zeros((100, 2), dtype=np.float32) if qv is None else qv
    return EndpointStateMappingRequest(
        native_context=context,
        observation_qv=qv,
        sampling_parameter_names=PARAMETER_NAMES,
        sampling_coordinates_11d=tuple(float(i) for i in range(11)),
        physical_parameters_by_name={
            name: float(i + 1) for i, name in enumerate(PARAMETER_NAMES)
        },
    )


def test_context_retains_same_native_objects_and_engine_provenance():
    engine = FakeEngine()
    engine._zero_anchor_discharge_capacity_ah = 0.0
    engine.input_source["source_member"] = "declared/D_1.csv"
    engine.input_source["nested"] = {"declared": "before"}
    native_state = engine._state
    boundary = engine.boundary
    pending_handoff = engine._pending_handoff

    context = NativeEndpointContext.from_engine(engine)

    assert context.native_solution is native_state
    assert context.boundary is boundary
    assert context.pending_handoff is pending_handoff
    assert context.cell_id == 1
    assert context.rpt_cycle == 100
    assert context.source_phase == "rpt100_full_discharge_terminal"
    assert context.source_status == "pybamm_solution"
    assert context.source_member is None
    assert context.source_identity_verified is False
    assert context.measured_q0_event_verified is False
    assert context.mechanical_lam_increment_mol == 2.5e-7
    assert context.model_time_s == 12345.0
    assert context.soc_zero_anchor_discharge_capacity_ah == 0.0
    assert context.seven_d_log10_values == engine.log10_7d_parameters
    assert context.sei_reference_thickness_m == 4.8e-9
    engine.input_source["nested"]["declared"] = "after"
    assert context.source_input_metadata["nested"]["declared"] == "before"


def test_context_preserves_unverified_state_metadata_and_requires_phase():
    engine = FakeEngine()
    engine._prepared = False

    context = NativeEndpointContext.from_engine(engine)
    assert context.native_solution is engine._state
    assert context.source_identity_verified is False
    assert context.measured_q0_event_verified is False

    engine._state_provenance.pop("phase")
    with pytest.raises(ValueError, match="source phase"):
        NativeEndpointContext.from_engine(engine)

    engine._state_provenance["phase"] = "rpt100_full_discharge_terminal"
    engine._state_provenance.pop("rpt_cycle")
    with pytest.raises(ValueError, match="rpt_cycle"):
        NativeEndpointContext.from_engine(engine)


def test_request_carries_all_11_sampling_and_physical_values_separately():
    source_qv = np.arange(200, dtype=np.float32).reshape(100, 2)
    request = make_request(qv=source_qv)

    assert request.sampling_parameter_names == PARAMETER_NAMES
    assert request.sampling_coordinates_11d == tuple(float(i) for i in range(11))
    assert dict(request.physical_parameters_by_name) == {
        name: float(i + 1) for i, name in enumerate(PARAMETER_NAMES)
    }
    assert request.observation_qv.shape == (100, 2)
    assert request.observation_qv.dtype == np.float32
    assert request.observation_qv.flags.writeable is False
    assert request.observation_qv is not source_qv
    np.testing.assert_array_equal(request.observation_qv, source_qv)
    source_qv[0, 0] = -1.0
    assert request.observation_qv[0, 0] == np.float32(0.0)


@pytest.mark.parametrize(
    "names, coordinates, physical",
    [
        (PARAMETER_NAMES[:-1], tuple(range(10)), {name: 1.0 for name in PARAMETER_NAMES[:-1]}),
        (PARAMETER_NAMES, tuple(range(10)), {name: 1.0 for name in PARAMETER_NAMES}),
        (PARAMETER_NAMES, tuple(range(11)), {name: 1.0 for name in PARAMETER_NAMES[:-1]}),
    ],
)
def test_request_rejects_incomplete_11d_target(names, coordinates, physical):
    with pytest.raises(ValueError, match="eleven"):
        EndpointStateMappingRequest(
            native_context=NativeEndpointContext.from_engine(FakeEngine()),
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            sampling_parameter_names=names,
            sampling_coordinates_11d=coordinates,
            physical_parameters_by_name=physical,
        )


def test_missing_mapping_raises_instead_of_identity_or_thermal_fallback():
    request = make_request()

    with pytest.raises(EndpointStateMappingUnavailable, match="not implemented"):
        apply_endpoint_state_mapping(request)


def test_explicit_mapping_result_is_payload_not_a_solved_solution():
    request = make_request()
    result = EndpointStateMappingResult(
        request=request,
        mapping_name="component_fixture_only",
        mapped_initial_conditions={"opaque_state_payload": (1.0, 2.0)},
        inventories_before={"wet_particle_li": 1.0},
        inventories_after={"wet_particle_li": 1.2},
        external_correction_delta={"wet_particle_li": 0.2},
    )

    returned = apply_endpoint_state_mapping(request, mapper=lambda candidate: result)

    assert returned is result
    assert returned.request is request
    assert returned.state_transition_kind == "explicit_endpoint_state_mapping"
    assert returned.inventories_before == {"wet_particle_li": 1.0}
    assert returned.inventories_after == {"wet_particle_li": 1.2}
    assert returned.external_correction_delta == {"wet_particle_li": 0.2}
    assert not hasattr(returned, "solution")


def test_mapping_result_for_another_request_is_rejected():
    request = make_request()
    other_request = make_request()
    wrong_result = EndpointStateMappingResult(
        request=other_request,
        mapping_name="component_fixture_only",
        mapped_initial_conditions={"opaque_state_payload": (1.0,)},
    )

    with pytest.raises(ValueError, match="same mapping request"):
        apply_endpoint_state_mapping(request, mapper=lambda candidate: wrong_result)


def test_particle_projection_preserves_eps_ratio_and_concentration_gradient():
    eps_native = np.asarray([0.3, 0.5, 0.7], dtype=np.float64)
    c_native = np.asarray(
        [[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]],
        dtype=np.float64,
    )
    axial_weights = np.asarray([1.0, 2.0, 1.0])
    radial_weights = np.asarray([0.25, 0.75])
    eps_mean = float(np.average(eps_native, weights=axial_weights))

    result = project_particle_fields(
        eps_native,
        c_native,
        axial_volume_weights=axial_weights,
        radial_volume_weights=radial_weights,
        eps_s_target=0.6,
        theta_target=0.35,
        c_s_max_mol_m3=1000.0,
        eps_s_upper=0.9,
        geometric_area_m2=0.076,
        accessible_fraction=0.7,
        electrode_thickness_m=85e-6,
        particle_radius_m=7.5e-6,
    )

    np.testing.assert_allclose(
        result.eps_s_after / result.eps_s_before,
        np.full(3, 0.6 / eps_mean),
    )
    np.testing.assert_allclose(
        result.c_s_after_mol_m3 - result.c_s_before_mol_m3,
        np.full((3, 2), result.c_offset_mol_m3),
    )
    assert result.eps_s_target_volume_mean == pytest.approx(0.6)
    assert result.c_s_native_mean_under_target_eps_mol_m3 + result.c_offset_mol_m3 == pytest.approx(
        350.0
    )
    assert result.particle_lithium_after_mol - result.particle_lithium_before_mol == pytest.approx(
        result.delta_particle_lithium_mol
    )
    assert result.particle_radius_m == 7.5e-6
    assert result.c_s_after_mol_m3.flags.writeable is False
    assert result.state_transition_kind == "particle_field_projection_payload_only"


@pytest.mark.parametrize(
    "eps_native, c_native, eps_target, theta_target, eps_upper",
    [
        ([0.2, 0.8], [[100.0], [200.0]], 0.8, 0.3, 1.0),
        ([0.4, 0.6], [[0.0, 1000.0], [0.0, 1000.0]], 0.5, 1.0, 0.8),
    ],
)
def test_particle_projection_rejects_bounds_without_clipping(
    eps_native, c_native, eps_target, theta_target, eps_upper
):
    with pytest.raises(ValueError, match="outside|exceeds"):
        project_particle_fields(
            np.asarray(eps_native, dtype=np.float64),
            np.asarray(c_native, dtype=np.float64),
            axial_volume_weights=np.ones(len(eps_native)),
            radial_volume_weights=np.ones(np.asarray(c_native).shape[1]),
            eps_s_target=eps_target,
            theta_target=theta_target,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=eps_upper,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


def test_particle_projection_requires_one_dimensional_radial_weights():
    with pytest.raises(ValueError, match="one-dimensional"):
        project_particle_fields(
            np.asarray([0.4, 0.6]),
            np.asarray([[100.0, 200.0], [300.0, 400.0]]),
            axial_volume_weights=np.ones(2),
            radial_volume_weights=np.ones((1, 2)),
            eps_s_target=0.5,
            theta_target=0.3,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=0.8,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


def test_particle_projection_rejects_active_material_upper_bound_above_one():
    with pytest.raises(ValueError, match="eps_s_upper"):
        project_particle_fields(
            np.asarray([0.4, 0.6]),
            np.asarray([[100.0, 200.0], [300.0, 400.0]]),
            axial_volume_weights=np.ones(2),
            radial_volume_weights=np.ones(2),
            eps_s_target=0.5,
            theta_target=0.3,
            c_s_max_mol_m3=1000.0,
            eps_s_upper=1.01,
            geometric_area_m2=0.076,
            accessible_fraction=1.0,
            electrode_thickness_m=85e-6,
            particle_radius_m=7.5e-6,
        )


from pathlib import Path
from types import SimpleNamespace
import json

from degradation.joule_mj1_endpoint_state import (
    EndpointCheckpoint,
    load_endpoint_checkpoint,
    save_endpoint_checkpoint,
)


def _checkpoint_payload(tmp_path: Path):
    return {
        "cell_id": 1,
        "rpt_cycle": 200,
        "batch": {"batch_index": 18, "kind": "full_charge", "mode_c_rate": 0.1},
        "solution": SimpleNamespace(marker="native-state"),
        "boundary": SimpleNamespace(marker="boundary"),
        "handoff": SimpleNamespace(marker="handoff"),
        "mechanical_lam_increment_mol": 3.5e-7,
        "model_time_s": 1234.5,
        "seven_d_log10_values": (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        "sei_reference_thickness_m": 4.867e-9,
        "provenance": {
            "cell_id": 1,
            "rpt_cycle": 200,
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "state_kind": "pybamm_solution",
        },
    }


def test_endpoint_checkpoint_round_trips_native_objects_and_metadata(tmp_path):
    path = save_endpoint_checkpoint(tmp_path / "endpoint", _checkpoint_payload(tmp_path))

    checkpoint = load_endpoint_checkpoint(path)

    assert isinstance(checkpoint, EndpointCheckpoint)
    assert checkpoint.native_solution.marker == "native-state"
    assert checkpoint.boundary.marker == "boundary"
    assert checkpoint.pending_handoff.marker == "handoff"
    assert checkpoint.mechanical_lam_increment_mol == pytest.approx(3.5e-7)
    assert checkpoint.model_time_s == pytest.approx(1234.5)
    assert checkpoint.seven_d_log10_values == (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
    assert checkpoint.sei_reference_thickness_m == pytest.approx(4.867e-9)
    assert checkpoint.provenance["completed_event"] == "rpt200_full_charge_after_soc_pulses"
    metadata = json.loads((path.parent / "endpoint_checkpoint.json").read_text())
    assert metadata["rpt_cycle"] == 200
    assert metadata["batch"]["kind"] == "full_charge"
    assert "sha256" not in json.dumps(metadata).lower()


def test_endpoint_checkpoint_refuses_to_overwrite(tmp_path):
    directory = tmp_path / "endpoint"
    save_endpoint_checkpoint(directory, _checkpoint_payload(tmp_path))
    with pytest.raises(FileExistsError):
        save_endpoint_checkpoint(directory, _checkpoint_payload(tmp_path))


def test_context_accepts_missing_soc_anchor_for_pre_discharge_checkpoint(tmp_path):
    path = save_endpoint_checkpoint(tmp_path / "endpoint", _checkpoint_payload(tmp_path))
    checkpoint = load_endpoint_checkpoint(path)

    context = NativeEndpointContext.from_rpt_checkpoint(
        checkpoint,
        source_input_metadata={"source_member": "declared/DM_1.csv"},
    )

    assert context.cell_id == 1
    assert context.rpt_cycle == 200
    assert context.source_phase == "rpt200_full_charge_after_soc_pulses"
    assert context.source_status == "pybamm_solution"
    assert context.soc_zero_anchor_discharge_capacity_ah is None
    assert context.model_time_s == pytest.approx(1234.5)
    assert context.seven_d_log10_values == (-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0)
    assert context.sei_reference_thickness_m == pytest.approx(4.867e-9)
    assert context.native_solution is checkpoint.native_solution
    assert context.boundary is checkpoint.boundary
    assert context.pending_handoff is checkpoint.pending_handoff


def test_from_engine_still_requires_a_finite_soc_anchor():
    engine = FakeEngine()
    engine._zero_anchor_discharge_capacity_ah = None
    with pytest.raises(ValueError, match="soc_zero_anchor"):
        NativeEndpointContext.from_engine(engine)
