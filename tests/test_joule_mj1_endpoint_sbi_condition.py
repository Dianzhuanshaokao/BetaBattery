from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from identification_11d.endpoint_condition import (
    EXPECTED_ALGEBRAIC_STATE_DIMENSION,
    EXPECTED_CONDITION_DIMENSION,
    EXPECTED_DIFFERENTIAL_STATE_DIMENSION,
    EndpointConditionProjector,
    EndpointConditionUnsupported,
    extract_endpoint_native_condition,
    fit_endpoint_condition_projector,
    fit_endpoint_condition_scaler,
)
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.endpoint_state import NativeEndpointContext
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff


RPT200_PHASE = "rpt200_full_charge_after_soc_pulses"
SEVEN_D = (-17.8, -4.4, -6.6, -9.9, -14.2, -9.8, -23.0)


class _Value:
    def __init__(self, value):
        self.value = value

    def evaluate(self, *, inputs):
        assert inputs == {"accessible_fraction": 0.9}
        return self.value


class _Variable:
    def __init__(self, name, scale, reference, domains=None):
        self.name = name
        self.scale = _Value(scale)
        self.reference = _Value(reference)
        self.domains = domains or {}


class _Submesh:
    def __init__(self, count):
        self.npts = count
        self.nodes = np.linspace(0.0, 1.0, count)
        self.edges = np.linspace(0.0, 1.0, count + 1)


def _equation_variables():
    negative = {"primary": ["negative electrode"]}
    positive = {"primary": ["positive electrode"]}
    electrolyte = {
        "primary": ["negative electrode", "separator", "positive electrode"]
    }
    particle_n = {"primary": ["negative electrode"], "secondary": ["negative particle"]}
    particle_p = {"primary": ["positive electrode"], "secondary": ["positive particle"]}
    definitions = [
        ("Discharge capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Throughput capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Negative particle crack length [m]", 5, 2e-8, 0.0, negative),
        ("Loss of lithium due to loss of active material in negative electrode [mol]", 1, 1.0, 0.0, {}),
        ("Negative electrode active material volume fraction", 5, 1.0, 0.0, negative),
        ("Loss of lithium due to loss of active material in positive electrode [mol]", 1, 1.0, 0.0, {}),
        ("Positive electrode active material volume fraction", 5, 1.0, 0.0, positive),
        ("Negative particle concentration [mol.m-3]", 50, 42102.0, 0.0, particle_n),
        ("Positive particle concentration [mol.m-3]", 50, 50975.0, 0.0, particle_p),
        ("Porosity times concentration [mol.m-3]", 13, 1200.0, 0.0, electrolyte),
        ("Negative SEI concentration [mol.m-3]", 5, 33.85121259335709, 0.0, negative),
        ("Negative SEI on cracks concentration [mol.m-3]", 5, 33.85121259335709, 0.0, negative),
        ("Negative lithium plating concentration [mol.m-3]", 5, 1e-5, 0.0, negative),
        ("Negative dead lithium concentration [mol.m-3]", 5, 1e-5, 0.0, negative),
    ]
    rhs = []
    algebraic = []
    index = 0
    slices = OrderedDict()
    for name, count, scale, reference, domains in definitions:
        variable = _Variable(name, scale, reference, domains)
        rhs.append(variable)
        slices[variable] = [slice(index, index + count)]
        index += count
    assert index == EXPECTED_DIFFERENTIAL_STATE_DIMENSION

    algebraic_definitions = [
        ("Total negative electrode interfacial current density variable [A.m-2]", 5, 1.0, 0.0, negative),
        ("Negative electrode potential [V]", 5, 1.0, 0.0, negative),
        ("Positive electrode potential [V]", 5, 1.0, 4.1822852295025905, positive),
        ("Electrolyte potential [V]", 13, 1.0, -0.08245480935010242, electrolyte),
        ("Current variable [A]", 1, 3.5, 0.0, {}),
    ]
    for name, count, scale, reference, domains in algebraic_definitions:
        variable = _Variable(name, scale, reference, domains)
        algebraic.append(variable)
        slices[variable] = [slice(index, index + count)]
        index += count
    assert index == EXPECTED_DIFFERENTIAL_STATE_DIMENSION + EXPECTED_ALGEBRAIC_STATE_DIMENSION
    return rhs, algebraic, slices


class _NativeModel:
    def __init__(self, *, gap=False, wrong_alg_dimension=False):
        rhs_variables, algebraic_variables, self.y_slices = _equation_variables()
        if gap:
            variable = rhs_variables[1]
            self.y_slices[variable] = [slice(2, 3)]
        self.rhs = OrderedDict((variable, object()) for variable in rhs_variables)
        self.algebraic = OrderedDict((variable, object()) for variable in algebraic_variables)
        self.len_rhs = EXPECTED_DIFFERENTIAL_STATE_DIMENSION
        self.len_alg = EXPECTED_ALGEBRAIC_STATE_DIMENSION - int(wrong_alg_dimension)
        self.len_rhs_and_alg = self.len_rhs + self.len_alg
        self.options = {"particle shape": "Fickian diffusion", "thermal": "isothermal"}
        self.mesh = {
            "negative electrode": _Submesh(5),
            "separator": _Submesh(3),
            "positive electrode": _Submesh(5),
            "negative particle": _Submesh(10),
            "positive particle": _Submesh(10),
        }
        for index in range(6):
            alias = _Variable(f"alias {index}", 1.0, 0.0)
            self.y_slices[alias] = [slice(index, index + 1)]


class _Solution:
    def __init__(self, model, *, state_offset=0.0):
        self.all_models = [model]
        self.all_inputs = [{"accessible_fraction": 0.9}]
        raw = np.arange(model.len_rhs_and_alg, dtype=np.float64) / 10.0 + state_offset
        self.all_ys = [raw[:, None]]


def _solid(amount=0.01):
    return SolidLithiumInventory(
        negative_particles_mol=amount,
        positive_particles_mol=amount * 2,
        planar_sei_mol=amount * 3,
        crack_sei_mol=amount * 4,
        plated_mol=amount * 5,
        dead_mol=amount * 6,
    )


def _boundary():
    local = DryoutBoundary(
        pore_volume_m3=1.0,
        jelly_roll_liquid_volume_m3=1.0,
        reservoir_volume_m3=0.1,
        jelly_roll_lithium_mol=0.01,
        jelly_roll_ec_mol=0.02,
        reservoir_lithium_mol=0.001,
        reservoir_ec_mol=0.002,
        effective_wetted_fraction=1.0,
    )
    return AccessibleDomainBoundary(
        accessible_fraction=0.9,
        dry_pore_volume_m3=0.1,
        local=local,
        dry_solid_increment=_solid(),
    )


def _handoff():
    return WettedDomainHandoff(
        source_fraction=0.9,
        target_fraction=0.8,
        source_liquid_lithium_mol=0.01,
        target_liquid_lithium_mol=0.009,
        target_pore_volume_m3=1.0,
        target_solid_lithium=_solid(0.02),
    )


def _context(
    cell_id=8,
    *,
    rpt_cycle=200,
    model=None,
    state_offset=0.0,
    phase=RPT200_PHASE,
    boundary=None,
    handoff=None,
):
    model = _NativeModel() if model is None else model
    solution = _Solution(model, state_offset=state_offset)
    return NativeEndpointContext(
        cell_id=cell_id,
        rpt_cycle=rpt_cycle,
        source_phase=phase,
        source_status="pybamm_solution",
        source_member=f"D/D_{cell_id}.csv",
        native_solution=solution,
        boundary=_boundary() if boundary is None else boundary,
        mechanical_lam_increment_mol=2.0e-8 + cell_id * 1.0e-10,
        pending_handoff=_handoff() if handoff is None else handoff,
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=1000.0 + cell_id,
        seven_d_log10_values=SEVEN_D,
        sei_reference_thickness_m=4.867e-9,
        source_state_provenance={
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "completed_event": phase,
            "state_kind": "pybamm_solution",
            "protocol_code": "DMMMM",
            "full_rpt_protocol_complete": False,
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={"cell_id": cell_id, "rpt_cycle": rpt_cycle},
    )


def test_extracts_full_differential_state_and_only_appends_registered_scalars():
    condition = extract_endpoint_native_condition(_context())

    assert condition.values.shape == (EXPECTED_CONDITION_DIMENSION,)
    assert condition.values.dtype == np.float64
    assert len(condition.field_names) == len(condition.field_units) == 188
    assert condition.context_metadata["cell_id"] == 8
    assert condition.context_metadata["source_protocol_history"] == "DMMMM"
    assert "cell_id" not in condition.field_names
    assert "source_protocol_history" not in condition.field_names
    assert "model_time_s" not in condition.field_names
    assert condition.layout_signature["differential_dimension"] == 152
    assert condition.layout_signature["algebraic_dimension"] == 29
    assert condition.layout_signature["source_phase"] == RPT200_PHASE
    assert condition.field_names[0].startswith("native_differential_state.")

    # First differential state uses scale=1/reference=0, and the algebraic
    # state block must not appear in the 188D condition.
    assert condition.values[0] == 0.0
    assert condition.values[151] == pytest.approx(0.000151)
    assert condition.field_names[152:159] == tuple(f"seven_d_log10_{i}" for i in range(7))
    assert condition.values[152:159] == pytest.approx(SEVEN_D)
    assert condition.field_names[159:161] == (
        "sei_reference_thickness_m",
        "mechanical_lam_increment_mol",
    )
    assert condition.field_names[161] == "boundary.accessible_fraction"
    assert condition.field_names[177] == "handoff.source_fraction"
    assert condition.field_names[-1] == "handoff.target_solid_lithium.dead_mol"

    c_s_negative = next(
        block for block in condition.blocks
        if block.name == "native_differential_state.Negative particle concentration [mol.m-3]"
    )
    assert c_s_negative.shape == (5, 10)
    assert c_s_negative.unit == "mol.m-3"
    assert c_s_negative.scale_values == (42102.0,) * 50
    assert c_s_negative.reference_values == (0.0,) * 50


def test_rejects_missing_handoff_and_mixed_phase_without_defaults():
    context = _context()
    with pytest.raises(EndpointConditionUnsupported, match="handoff"):
        extract_endpoint_native_condition(replace(context, pending_handoff=object()))
    with pytest.raises(EndpointConditionUnsupported, match="phase"):
        extract_endpoint_native_condition(_context(phase="rpt200_0p1c_discharge_complete"))


def test_rejects_differential_slice_gap_or_wrong_dae_layout():
    with pytest.raises(EndpointConditionUnsupported, match="cover"):
        extract_endpoint_native_condition(_context(model=_NativeModel(gap=True)))
    with pytest.raises(EndpointConditionUnsupported, match="layout"):
        extract_endpoint_native_condition(_context(model=_NativeModel(wrong_alg_dimension=True)))


def test_scaler_uses_train_cells_equally_and_roundtrips_frozen_parameters():
    contexts = [
        extract_endpoint_native_condition(_context(cell_id=cell, state_offset=cell))
        for cell in (8, 21, 33)
    ]
    scaler = fit_endpoint_condition_scaler(contexts, training_cell_ids=(8, 21, 33))
    assert scaler.mean.shape == scaler.scale.shape == (188,)
    assert scaler.training_cell_ids == (8, 21, 33)
    assert scaler.transformed_dtype == "float32"
    np.testing.assert_allclose(scaler.mean[0], np.mean([8.0, 21.0, 33.0]))
    np.testing.assert_allclose(scaler.std[0], np.std([8.0, 21.0, 33.0], ddof=0))
    assert scaler.transform(contexts[0]).shape == (188,)
    assert scaler.transform(contexts[0]).dtype == np.float32

    restored = type(scaler).from_dict(scaler.to_dict())
    np.testing.assert_array_equal(restored.mean, scaler.mean)
    np.testing.assert_array_equal(restored.scale, scaler.scale)
    np.testing.assert_array_equal(restored.transform(contexts[1]), scaler.transform(contexts[1]))


def test_constant_training_feature_is_zero_but_query_shift_is_unsupported():
    contexts = [
        extract_endpoint_native_condition(_context(cell_id=cell, state_offset=cell))
        for cell in (8, 21, 33)
    ]
    scaler = fit_endpoint_condition_scaler(contexts, training_cell_ids=(8, 21, 33))
    index = contexts[0].field_names.index("seven_d_log10_0")
    assert bool(scaler.constant_mask[index]) is True
    assert scaler.transform(contexts[0])[index] == 0.0

    shifted = contexts[0].values.copy()
    shifted[index] += 0.1
    unsupported = replace(contexts[0], values=shifted)
    with pytest.raises(EndpointConditionUnsupported, match="constant training feature"):
        scaler.transform(unsupported)


def test_scaler_requires_exact_training_cell_groups_and_same_fixed_layout():
    contexts = [
        extract_endpoint_native_condition(_context(cell_id=cell, state_offset=cell))
        for cell in (8, 21, 33)
    ]
    with pytest.raises(EndpointConditionUnsupported, match="training cell"):
        fit_endpoint_condition_scaler(contexts[:2], training_cell_ids=(8, 21, 33))
    with pytest.raises(EndpointConditionUnsupported, match="duplicate cell"):
        fit_endpoint_condition_scaler(
            [contexts[0], contexts[0]], training_cell_ids=(8, 21)
        )
    with pytest.raises(EndpointConditionUnsupported, match="candidate settings"):
        extract_endpoint_native_condition(
            replace(
                _context(),
                source_state_provenance={
                    "cell_id": 8,
                    "rpt_cycle": 200,
                    "completed_event": RPT200_PHASE,
                    "state_kind": "pybamm_solution",
                },
            )
        )


def test_cell_specific_state_scales_are_unscaled_but_not_bound_into_layout():
    cell_a_model = _NativeModel()
    cell_b_model = _NativeModel()
    first_state_variable = next(iter(cell_b_model.rhs))
    first_state_variable.scale = _Value(2.0)
    first_state_variable.reference = _Value(1.0)

    cell_a = extract_endpoint_native_condition(_context(cell_id=8, model=cell_a_model))
    cell_b_context = _context(cell_id=21, model=cell_b_model)
    cell_b_context = replace(
        cell_b_context,
        source_state_provenance={
            **dict(cell_b_context.source_state_provenance),
            "protocol_code": "DMMHD",
        },
    )
    cell_b = extract_endpoint_native_condition(cell_b_context)

    assert cell_a.layout_signature == cell_b.layout_signature
    assert cell_a.context_metadata["source_protocol_history"] == "DMMMM"
    assert cell_b.context_metadata["source_protocol_history"] == "DMMHD"
    assert "source_protocol_history" not in cell_b.field_names
    assert cell_a.values[0] == 0.0
    assert cell_b.values[0] == 1.0
    assert cell_a.blocks[0].scale_values == (1.0,)
    assert cell_b.blocks[0].scale_values == (2.0,)

    scaler = fit_endpoint_condition_scaler(
        (cell_a, cell_b), training_cell_ids=(8, 21)
    )
    # A reusable scaler carries the shared axis/layout, not the first cell's
    # raw-state scale/reference values.
    assert scaler.blocks[0].scale_values == ()
    assert scaler.blocks[0].reference_values == ()
    fitted_mean = scaler.mean.copy()
    scaler.transform(cell_b)
    np.testing.assert_array_equal(scaler.mean, fitted_mean)


def test_scaler_floors_near_constant_solver_noise_without_breaking_queries_or_legacy():
    contexts = []
    # Reproduce 0 < std <= 1e-10 solver noise in col 2 while col 165 has real 1e-9 scale.
    offsets = (0.0, 1.0e-13, 5.0e-13)
    phys_offsets = (0.0, 1.5e-9, 3.0e-9)
    for cell_id, noise, phys in zip((8, 21, 33), offsets, phys_offsets, strict=True):
        base = extract_endpoint_native_condition(_context(cell_id=cell_id, state_offset=cell_id))
        values = base.values.copy()
        values[2] = 2.0e-8 + noise
        values[165] = 1.0e-7 + phys
        contexts.append(replace(base, values=values))

    scaler = fit_endpoint_condition_scaler(contexts, training_cell_ids=(8, 21, 33))
    assert not bool(scaler.constant_mask[2])
    assert bool(scaler.near_constant_mask[2])
    assert not bool(scaler.near_constant_mask[165])
    assert scaler.scale[2] == 1.0
    assert scaler.std[2] == pytest.approx(np.std(2.0e-8 + np.asarray(offsets), ddof=0))
    assert scaler.scale[165] == pytest.approx(scaler.std[165])

    heldout_vals = contexts[0].values.copy()
    heldout_vals[2] = 2.0e-8 + 6.0e-12
    heldout = replace(
        contexts[0],
        values=heldout_vals,
        context_metadata={**dict(contexts[0].context_metadata), "cell_id": 38},
    )
    z = scaler.transform(heldout)
    assert abs(float(z[2])) < 1e-9

    restored = type(scaler).from_dict(scaler.to_dict())
    assert contexts[0].field_names[2] in restored.near_constant_columns
    np.testing.assert_array_equal(restored.scale, scaler.scale)

    legacy_payload = scaler.to_dict()
    legacy_payload.pop("near_constant_columns", None)
    legacy_payload.pop("near_constant_std_threshold", None)
    legacy_restored = type(scaler).from_dict(legacy_payload)
    assert legacy_restored.near_constant_columns == ()
    np.testing.assert_array_equal(legacy_restored.scale, scaler.scale)


def test_condition_projector_fits_train_cell_svd_rank_without_bypassing_constant_checks():
    contexts = [
        extract_endpoint_native_condition(_context(cell_id=cell, state_offset=cell))
        for cell in (8, 21, 33, 47)
    ]
    scaler = fit_endpoint_condition_scaler(contexts, training_cell_ids=(8, 21, 33, 47))
    # 4 centered training cells span at most rank 3, so rank=10 caps cleanly at <= 3.
    projector = fit_endpoint_condition_projector(
        scaler, contexts, mode="svd", rank=10
    )
    assert isinstance(projector, EndpointConditionProjector)
    assert projector.output_dim <= 3
    assert len(projector.field_names) == projector.output_dim
    assert projector.projection_matrix.shape == (projector.output_dim, EXPECTED_CONDITION_DIMENSION)
    np.testing.assert_allclose(
        projector.projection_matrix @ projector.projection_matrix.T,
        np.eye(projector.output_dim),
        atol=1e-10,
    )

    projected = projector.transform(contexts[1])
    assert projected.shape == (projector.output_dim,)
    assert projected.dtype == np.float32

    # Constant feature guard from wrapped scaler stays active after projection.
    const_idx = contexts[0].field_names.index("seven_d_log10_0")
    shifted_vals = contexts[0].values.copy()
    shifted_vals[const_idx] += 0.25
    with pytest.raises(EndpointConditionUnsupported, match="constant training feature"):
        projector.transform(replace(contexts[0], values=shifted_vals))

    roundtrip = EndpointConditionProjector.from_dict(projector.to_dict())
    np.testing.assert_array_equal(roundtrip.transform(contexts[2]), projector.transform(contexts[2]))

    identity = fit_endpoint_condition_projector(scaler, contexts, mode="identity")
    assert identity.output_dim == EXPECTED_CONDITION_DIMENSION
    np.testing.assert_array_equal(identity.transform(contexts[0]), scaler.transform(contexts[0]))


def test_condition_projector_whitening_unit_train_variance_and_roundtrip():
    contexts = [
        extract_endpoint_native_condition(_context(cell_id=cell, state_offset=cell * 1.7))
        for cell in (8, 21, 33, 47)
    ]
    scaler = fit_endpoint_condition_scaler(contexts, training_cell_ids=(8, 21, 33, 47))
    whitened = fit_endpoint_condition_projector(scaler, contexts, mode="svd", rank=3, whiten=True)
    assert whitened.whiten is True
    assert whitened.component_scales is not None
    assert len(whitened.component_scales) == whitened.output_dim
    # Orthonormal SVD rows remain intact while output transforms are unit training std.
    np.testing.assert_allclose(
        whitened.projection_matrix @ whitened.projection_matrix.T,
        np.eye(whitened.output_dim),
        atol=1e-10,
    )
    train_proj = np.stack([whitened.transform(c) for c in contexts], axis=0)
    np.testing.assert_allclose(np.mean(train_proj, axis=0), np.zeros(whitened.output_dim), atol=1e-5)
    np.testing.assert_allclose(np.std(train_proj, axis=0, ddof=0), np.ones(whitened.output_dim), atol=1e-5)

    roundtrip = EndpointConditionProjector.from_dict(whitened.to_dict())
    assert roundtrip.whiten is True
    assert roundtrip.component_scales == whitened.component_scales
    np.testing.assert_array_equal(roundtrip.transform(contexts[2]), whitened.transform(contexts[2]))

    with pytest.raises(EndpointConditionUnsupported, match="mode='svd'"):
        fit_endpoint_condition_projector(scaler, contexts, mode="identity", whiten=True)


def test_multi_rpt_condition_scaler_and_projector_preserve_single_phase_default_and_cell_equal_weights():
    from identification_11d.endpoint_condition import MULTI_RPT_SOURCE_PHASES

    assert MULTI_RPT_SOURCE_PHASES == (
        "rpt200_full_charge_after_soc_pulses",
        "rpt300_full_charge_after_soc_pulses",
        "rpt400_full_charge_after_soc_pulses",
    )

    # Legacy default extraction MUST still reject non-RPT200 phases.
    ctx_300 = _context(cell_id=8, rpt_cycle=300, phase="rpt300_full_charge_after_soc_pulses", state_offset=10.0)
    with pytest.raises(EndpointConditionUnsupported, match="phase"):
        extract_endpoint_native_condition(ctx_300)

    # Disallowed phases (e.g. rpt500 or post-discharge) must still be rejected even with multi-RPT phases.
    ctx_500 = _context(cell_id=8, rpt_cycle=500, phase="rpt500_full_charge_after_soc_pulses", state_offset=20.0)
    with pytest.raises(EndpointConditionUnsupported, match="phase"):
        extract_endpoint_native_condition(ctx_500, allowed_source_phases=MULTI_RPT_SOURCE_PHASES)

    # Cell 8 has 3 RPT endpoints (200, 300, 400); Cell 21 has 2 (200, 300).
    # Each training cell must still carry equal total weight (0.5 each) in scaler mean/std.
    c8_200 = extract_endpoint_native_condition(
        _context(cell_id=8, rpt_cycle=200, phase=MULTI_RPT_SOURCE_PHASES[0], state_offset=1.0),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )
    c8_300 = extract_endpoint_native_condition(
        _context(cell_id=8, rpt_cycle=300, phase=MULTI_RPT_SOURCE_PHASES[1], state_offset=2.0),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )
    c8_400 = extract_endpoint_native_condition(
        _context(cell_id=8, rpt_cycle=400, phase=MULTI_RPT_SOURCE_PHASES[2], state_offset=3.0),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )
    c21_200 = extract_endpoint_native_condition(
        _context(cell_id=21, rpt_cycle=200, phase=MULTI_RPT_SOURCE_PHASES[0], state_offset=10.0),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )
    c21_300 = extract_endpoint_native_condition(
        _context(cell_id=21, rpt_cycle=300, phase=MULTI_RPT_SOURCE_PHASES[1], state_offset=20.0),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )

    contexts = [c8_200, c8_300, c8_400, c21_200, c21_300]
    scaler = fit_endpoint_condition_scaler(
        contexts,
        training_cell_ids=(8, 21),
        allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
    )
    # Equal weight across cells: cell 8 mean = (1+2+3)/3 = 2.0; cell 21 mean = (10+20)/2 = 15.0; overall mean = 8.5.
    weights = np.array([1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.25, 0.25], dtype=np.float64)
    vals = np.array([c.values[0] for c in contexts], dtype=np.float64)
    expected_mean = float(np.sum(weights * vals))
    expected_std = float(np.sqrt(np.sum(weights * (vals - expected_mean) ** 2)))
    assert scaler.mean[0] == pytest.approx(expected_mean)
    assert scaler.std[0] == pytest.approx(expected_std)
    assert scaler.allowed_source_phases == MULTI_RPT_SOURCE_PHASES

    # Transform succeeds across RPT200/300/400, rejects RPT500.
    z_400 = scaler.transform(c8_400)
    assert z_400.shape == (EXPECTED_CONDITION_DIMENSION,)
    bad_500 = replace(
        c8_400,
        layout_signature={**dict(c8_400.layout_signature), "source_phase": "rpt500_full_charge_after_soc_pulses"},
        context_metadata={**dict(c8_400.context_metadata), "rpt_cycle": 500},
    )
    with pytest.raises(EndpointConditionUnsupported, match="phase|layout"):
        scaler.transform(bad_500)

    # Duplicate (cell_id, rpt_cycle) must be rejected.
    with pytest.raises(EndpointConditionUnsupported, match="duplicate"):
        fit_endpoint_condition_scaler(
            [c8_200, c8_200, c21_200],
            training_cell_ids=(8, 21),
            allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
        )

    # Projector + serialization roundtrip.
    projector = fit_endpoint_condition_projector(
        scaler,
        contexts,
        mode="svd",
        rank=2,
        whiten=True,
    )
    restored = EndpointConditionProjector.from_dict(projector.to_dict())
    assert restored.scaler.allowed_source_phases == MULTI_RPT_SOURCE_PHASES
    np.testing.assert_array_equal(restored.transform(c8_400), projector.transform(c8_400))
    with pytest.raises(EndpointConditionUnsupported, match="phase|layout"):
        restored.transform(bad_500)
