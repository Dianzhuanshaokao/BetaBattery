"""Tests for conditional endpoint 11D training and candidate selection."""

from __future__ import annotations

from collections import OrderedDict
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_processing.mj1_raw_qv import load_config
from project_paths import results_root
from identification_11d.endpoint_condition import (
    EXPECTED_ALGEBRAIC_STATE_DIMENSION,
    EXPECTED_CONDITION_DIMENSION,
    EXPECTED_DIFFERENTIAL_STATE_DIMENSION,
    EndpointConditionScaler,
    extract_endpoint_native_condition,
    fit_endpoint_condition_projector,
    fit_endpoint_condition_scaler,
)
from identification_11d.endpoint_training import (
    build_endpoint_network_builder,
    build_endpoint_network_spec,
)
from identification_11d.startpoint_prior import domain_diagnostics
from cccv_simulation.dryout_bridge import DryoutBoundary
from cccv_simulation.endpoint_state import NativeEndpointContext
from cccv_simulation.wetted_domain import SolidLithiumInventory
from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from cccv_simulation.wetted_domain_forward import WettedDomainHandoff

ROOT = Path(__file__).resolve().parents[1]
RPT200_PHASE = "rpt200_full_charge_after_soc_pulses"


def test_endpoint_proposal_cv_float64_retry_uses_real_nflows_inverse():
    from torch import nn
    from nflows.distributions import Distribution
    from nflows.flows.base import Flow
    from nflows.transforms.coupling import PiecewiseRationalQuadraticCouplingTransform
    from sbi.neural_nets.estimators.nflows_flow import NFlowsFlow

    from identification_11d.endpoint_shared import _sample_endpoint_proposal_cv

    class _FixedNet(nn.Module):
        def __init__(self, output_dim, values):
            super().__init__()
            self.values = nn.Parameter(torch.as_tensor(values, dtype=torch.float32))
            # The real coupling transform reads this field before scaling its
            # width/height logits. Keeping it at one preserves the exact logits
            # used to reproduce the float32 discriminant failure below.
            self.hidden_features = 1

        def forward(self, inputs, context=None):
            return self.values.expand(inputs.shape[0], -1).clone()

    class _FixedDistribution(Distribution):
        def __init__(self, target):
            super().__init__()
            self.register_buffer("target", torch.as_tensor(target, dtype=torch.float32))

        def _log_prob(self, inputs, context):
            return torch.zeros(inputs.shape[0], device=inputs.device)

        def _sample(self, num_samples, context=None):
            if context is None:
                return self.target.expand(num_samples, -1)
            return self.target.expand(context.shape[0], num_samples, -1)

    # These are one actual nflows RQS inverse input and conditioner logits for
    # which float32 has a negative discriminant while float64 remains valid.
    widths = [-132.0198904198411, -186.70758594867303, 84.82488890861903, 294.6367612548129,
              245.9793359734436, -113.6292039493953, -193.19265663767, -359.6269388703414]
    heights = [-132.6037515738021, -225.230157493395, -112.6543746405554, 474.5279658044628,
               -277.2301575738023, 159.12813483530266, 225.58516926277173, -141.66441482626237]
    derivatives = [258.13453266311456, 94.33006805468742, -145.40288512425414, 314.941841863995,
                   -233.5817147453957, -150.18328143744, 310.80220979841135, -242.9441771626116,
                   164.39019995057822]
    logits = widths + heights + derivatives
    transform = PiecewiseRationalQuadraticCouplingTransform(
        mask=[0, 1],
        transform_net_create_fn=lambda _in_dim, out_dim: _FixedNet(out_dim, logits),
        num_bins=8,
        tails=None,
        tail_bound=1.0,
    )
    raw_flow = Flow(
        transform,
        _FixedDistribution([0.0, 0.9959993877455953]),
    )
    network = NFlowsFlow(raw_flow, torch.Size([2]), torch.Size([1]))
    condition = torch.zeros((1, 1), dtype=torch.float32)
    state_before = {name: value.detach().clone() for name, value in network.state_dict().items()}
    with pytest.raises(AssertionError):
        network.sample((1,), condition)
    torch.manual_seed(91)
    rng_before = torch.random.get_rng_state()
    expected_network = network.to(dtype=torch.float64)
    expected = expected_network.sample((1,), condition.to(dtype=torch.float64))
    network.to(dtype=torch.float32)
    torch.random.set_rng_state(rng_before)

    recovered = _sample_endpoint_proposal_cv(
        network,
        (1,),
        condition,
        context_label="test_proposal_cv",
    )
    recovered_repeat = _sample_endpoint_proposal_cv(
        network,
        (1,),
        condition,
        context_label="test_proposal_cv",
    )
    assert recovered.dtype == torch.float32
    assert torch.allclose(recovered, expected.to(dtype=torch.float32), atol=0.0, rtol=0.0)
    assert torch.equal(recovered, recovered_repeat)
    assert set(state_before) == set(network.state_dict())
    assert all(torch.equal(value, network.state_dict()[name]) for name, value in state_before.items())

    class _NonFiniteSampler(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1))

        def sample(self, sample_shape, condition):
            return torch.full((sample_shape[0], condition.shape[0], 2), float("inf"))

    with pytest.raises(RuntimeError, match="non-finite draws"):
        _sample_endpoint_proposal_cv(
            _NonFiniteSampler(),
            (1,),
            condition,
            context_label="test_nonfinite_proposal_cv",
        )


class _Val:
    def __init__(self, v: float):
        self.v = v

    def evaluate(self, *, inputs):
        return self.v


class _Var:
    def __init__(self, name: str, scale: float, ref: float, domains=None):
        self.name = name
        self.scale = _Val(scale)
        self.reference = _Val(ref)
        self.domains = domains or {}


class _Mesh:
    def __init__(self, n: int):
        self.npts = n
        self.nodes = np.linspace(0.0, 1.0, n)
        self.edges = np.linspace(0.0, 1.0, n + 1)


def _mock_condition(
    *,
    cell_id: int,
    disch_cap: float,
    thru_cap: float,
    sei_conc: float,
    rpt_cycle: int = 200,
):
    neg = {"primary": ["negative electrode"]}
    pos = {"primary": ["positive electrode"]}
    elyte = {"primary": ["negative electrode", "separator", "positive electrode"]}
    pn = {"primary": ["negative electrode"], "secondary": ["negative particle"]}
    pp = {"primary": ["positive electrode"], "secondary": ["positive particle"]}
    defs = [
        ("Discharge capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Throughput capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Negative particle crack length [m]", 5, 2e-8, 0.0, neg),
        ("Loss of lithium due to loss of active material in negative electrode [mol]", 1, 1.0, 0.0, {}),
        ("Negative electrode active material volume fraction", 5, 1.0, 0.0, neg),
        ("Loss of lithium due to loss of active material in positive electrode [mol]", 1, 1.0, 0.0, {}),
        ("Positive electrode active material volume fraction", 5, 1.0, 0.0, pos),
        ("Negative particle concentration [mol.m-3]", 50, 42102.0, 0.0, pn),
        ("Positive particle concentration [mol.m-3]", 50, 50975.0, 0.0, pp),
        ("Porosity times concentration [mol.m-3]", 13, 1200.0, 0.0, elyte),
        ("Negative SEI concentration [mol.m-3]", 5, 33.85, 0.0, neg),
        ("Negative SEI on cracks concentration [mol.m-3]", 5, 33.85, 0.0, neg),
        ("Negative lithium plating concentration [mol.m-3]", 5, 1e-5, 0.0, neg),
        ("Negative dead lithium concentration [mol.m-3]", 5, 1e-5, 0.0, neg),
    ]
    alg_defs = [
        ("Total negative electrode interfacial current density variable [A.m-2]", 5, 1.0, 0.0, neg),
        ("Negative electrode potential [V]", 5, 1.0, 0.0, neg),
        ("Positive electrode potential [V]", 5, 1.0, 4.18, pos),
        ("Electrolyte potential [V]", 13, 1.0, -0.08, elyte),
        ("Current variable [A]", 1, 3.5, 0.0, {}),
    ]
    rhs, alg, slices = [], [], OrderedDict()
    idx = 0
    for name, cnt, sc, rf, dom in defs:
        v = _Var(name, sc, rf, dom)
        rhs.append(v)
        slices[v] = [slice(idx, idx + cnt)]
        idx += cnt
    assert idx == EXPECTED_DIFFERENTIAL_STATE_DIMENSION
    for name, cnt, sc, rf, dom in alg_defs:
        v = _Var(name, sc, rf, dom)
        alg.append(v)
        slices[v] = [slice(idx, idx + cnt)]
        idx += cnt
    assert idx == EXPECTED_DIFFERENTIAL_STATE_DIMENSION + EXPECTED_ALGEBRAIC_STATE_DIMENSION

    model = SimpleNamespace(
        rhs=OrderedDict((v, object()) for v in rhs),
        algebraic=OrderedDict((v, object()) for v in alg),
        y_slices=slices,
        len_rhs=EXPECTED_DIFFERENTIAL_STATE_DIMENSION,
        len_alg=EXPECTED_ALGEBRAIC_STATE_DIMENSION,
        len_rhs_and_alg=EXPECTED_DIFFERENTIAL_STATE_DIMENSION + EXPECTED_ALGEBRAIC_STATE_DIMENSION,
        options={"particle shape": "Fickian diffusion", "thermal": "isothermal"},
        mesh={
            "negative electrode": _Mesh(5),
            "separator": _Mesh(3),
            "positive electrode": _Mesh(5),
            "negative particle": _Mesh(10),
            "positive particle": _Mesh(10),
        },
    )
    raw = np.linspace(0.1, 1.0, model.len_rhs_and_alg, dtype=np.float64) + 0.01 * cell_id
    raw[0] = disch_cap
    raw[1] = thru_cap
    raw[132:137] = sei_conc / 33.85
    sol = SimpleNamespace(all_models=[model], all_inputs=[{"accessible_fraction": 0.9}], all_ys=[raw[:, None]])
    solid = SolidLithiumInventory(0.1, 0.03, 0.001, 0.002, 0.0002, 1e-5)
    boundary = AccessibleDomainBoundary(
        accessible_fraction=0.9,
        dry_pore_volume_m3=0.1,
        local=DryoutBoundary(1.0, 1.0, 0.1, 0.01, 0.02, 0.001, 0.002, 1.0),
        dry_solid_increment=solid,
    )
    handoff = WettedDomainHandoff(0.9, 0.9, 0.01, 0.01, 1.0, solid)
    ctx = NativeEndpointContext(
        cell_id=cell_id,
        rpt_cycle=rpt_cycle,
        source_phase=RPT200_PHASE,
        source_status="pybamm_solution",
        source_member=f"D/D_{cell_id}.csv",
        native_solution=sol,
        boundary=boundary,
        mechanical_lam_increment_mol=1e-7,
        pending_handoff=handoff,
        model_time_s=1e5,
        seven_d_log10_values=(-17.8, -4.4, -6.6, -9.9, -14.2, -9.8, -23.0),
        sei_reference_thickness_m=5e-9,
        soc_zero_anchor_discharge_capacity_ah=None,
        source_state_provenance={"material_volume_porosity_candidate": True, "positive_current_candidate": True},
        source_input_metadata={},
    )
    return extract_endpoint_native_condition(ctx)


def test_excluded_field_names_zeros_cumulative_columns_and_roundtrips():
    c1 = _mock_condition(cell_id=8, disch_cap=0.0, thru_cap=640.0, sei_conc=40.0)
    c2 = _mock_condition(cell_id=21, disch_cap=0.0, thru_cap=640.0, sei_conc=70.0)
    excluded = (
        "native_differential_state.Discharge capacity [A.h][0]",
        "native_differential_state.Throughput capacity [A.h][0]",
    )
    scaler = fit_endpoint_condition_scaler(
        [c1, c2],
        training_cell_ids=[8, 21],
        excluded_field_names=excluded,
    )
    assert scaler.excluded_field_names == excluded

    projector = fit_endpoint_condition_projector(scaler, [c1, c2], mode="svd", rank=8, whiten=True)
    # Query has wildly shifted excluded columns (even if constant during training): must succeed & ignore them.
    q = _mock_condition(cell_id=22, disch_cap=-0.95, thru_cap=2950.0, sei_conc=55.0)
    z = scaler.transform(q)
    assert z.shape == (EXPECTED_CONDITION_DIMENSION,)
    assert z[0] == 0.0 and z[1] == 0.0
    assert np.allclose(projector.projection_matrix[:, :2], 0.0)

    payload = scaler.to_dict()
    reloaded = EndpointConditionScaler.from_dict(payload)
    assert reloaded.excluded_field_names == excluded
    assert np.allclose(reloaded.transform(q), z)

    # Legacy dict compatibility (no excluded_field_names key)
    legacy_payload = copy.deepcopy(payload)
    legacy_payload.pop("excluded_field_names")
    legacy = EndpointConditionScaler.from_dict(legacy_payload)
    assert legacy.excluded_field_names == ()


def test_sample_p_phys_ocv_mixture_enforces_domain_and_tiers():
    from identification_11d.endpoint_dataset import sample_p_phys_ocv_mixture

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    tiers = ((None, 0.2), (4.14, 0.3), (4.175, 0.5))
    coords_a, comp_a, rep_a = sample_p_phys_ocv_mixture(prior_cfg, 100, seed=123, tiers=tiers)
    coords_b, comp_b, _ = sample_p_phys_ocv_mixture(prior_cfg, 100, seed=123, tiers=tiers)

    assert np.array_equal(coords_a, coords_b)
    assert np.array_equal(comp_a, comp_b)
    assert coords_a.shape == (100, 11)
    assert comp_a.shape == (100,)
    assert set(comp_a.tolist()).issubset({0, 1, 2})
    assert (comp_a == 2).sum() >= 30

    diag = domain_diagnostics(coords_a, prior_cfg)
    assert diag["valid"].all()
    ocv = diag["ocv_v"]
    assert np.all(ocv[comp_a == 1] >= 4.14)
    assert np.all(ocv[comp_a == 2] >= 4.175)
    assert rep_a["tiers"] == [[None, 0.2], [4.14, 0.3], [4.175, 0.5]]


def test_dual_stream_embedding_build_save_load_and_scopes(tmp_path):
    from identification_11d.endpoint_train import EndpointSbiPosterior
    from identification_11d.startpoint_posterior import build_prior
    from identification_11d.endpoint_shared import _select_trainable_parameters

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    recipe = json.loads((ROOT / "configs/sbi_0p1c_posterior.json").read_text(encoding="utf-8"))
    base_flow = copy.deepcopy(recipe["flow"])
    base_flow["hidden_features"] = 64
    base_flow["num_transforms"] = 3
    base_flow["num_bins"] = 8
    base_flow["embedding"] = {
        "kind": "endpoint_dual_stream",
        "output_dim": 48,
        "q_hidden": 32,
        "v_hidden": 64,
        "cond_hidden": 32,
        "v_dropout": 0.05,
    }
    spec = build_endpoint_network_spec(
        base_flow,
        condition_dim=12,
        condition_feature_names=[f"c_{i}" for i in range(12)],
        condition_feature_units=["1"] * 12,
        condition_blocks=[{"name": "proj", "start": 0, "stop": 12, "shape": [12], "unit": "1", "source": "svd"}],
        condition_schema="projected_native_endpoint_v1",
    )
    builder = build_endpoint_network_builder(spec)
    rng = np.random.default_rng(0)
    from identification_11d.startpoint_prior import sample_prior

    coords, _ = sample_prior(prior_cfg, 32, seed=11)
    theta_t = torch.as_tensor(coords, dtype=torch.float32)
    x_t = torch.as_tensor(rng.normal(size=(32, 212)).astype(np.float32))
    net = builder(theta_t, x_t)
    assert net.net._embedding_net(x_t).shape == (32, 48)
    assert len(_select_trainable_parameters(net, "embedding_only")) > 0
    assert len(_select_trainable_parameters(net, "flow_only")) > 0

    spec["condition_projector"] = {
        "output_dim": 12,
        "field_names": [f"c_{i}" for i in range(12)],
        "field_units": ["1"] * 12,
        "blocks": [{"name": "proj", "start": 0, "stop": 12, "shape": [12], "unit": "1", "source": "svd"}],
        "scaler": {"condition_dimension": 188},
    }
    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "estimator_spec.json").write_text(json.dumps(spec), encoding="utf-8")
    torch.save(net.state_dict(), model_dir / "estimator.pt")
    loaded = EndpointSbiPosterior.load(model_dir, prior_cfg, device="cpu")
    draws = loaded.sample((4,), x=x_t[:1], show_progress_bars=False)
    assert draws.shape == (4, 11)


def test_atomic_proposal_loss_recovers_unbiased_posterior_from_biased_mixture():
    from identification_11d.endpoint_shared import train_shared_flow_updates
    from identification_11d.startpoint_posterior import build_prior

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    recipe = json.loads((ROOT / "configs/sbi_0p1c_posterior.json").read_text(encoding="utf-8"))
    flow = copy.deepcopy(recipe["flow"])
    flow["hidden_features"] = 64
    flow["num_transforms"] = 4
    flow["num_bins"] = 8
    spec = build_endpoint_network_spec(
        flow,
        condition_dim=2,
        condition_feature_names=["a", "b"],
        condition_feature_units=["1", "1"],
        condition_blocks=[{"name": "proj", "start": 0, "stop": 2, "shape": [2], "unit": "1", "source": "svd"}],
        condition_schema="projected_native_endpoint_v1",
    )
    # Biased mixture proposal skewed toward upper half of box on theta[:, 10]
    from identification_11d.endpoint_dataset import sample_p_phys_ocv_mixture

    coords, comp, _ = sample_p_phys_ocv_mixture(
        prior_cfg, 512, seed=5, tiers=((None, 0.25), (4.14, 0.75))
    )
    rng = np.random.default_rng(9)
    # Encode deterministic smooth row-major (100, 2) synthetic (Q, V) + 2D condition
    x = np.zeros((512, 202), dtype=np.float32)
    q_end = np.clip((coords[:, 10:11] - 0.1) * 2.0, 0.1, 1.0).astype(np.float32)
    qv = np.zeros((512, 100, 2), dtype=np.float32)
    qv[:, :, 0] = q_end * np.linspace(0.0, 1.0, 100, dtype=np.float32)[None, :]
    qv[:, :, 1] = np.clip(0.9 - 0.1 * coords[:, 10:11], 0.0, 1.0).astype(np.float32)
    x[:, :200] = qv.reshape(512, 200)
    x[:, 200:] = rng.normal(scale=0.1, size=(512, 2)).astype(np.float32)

    masks = (comp == 0)
    net, losses, stats = train_shared_flow_updates(
        spec,
        build_prior(prior_cfg, "cpu"),
        coords.astype(np.float32),
        x,
        training_recipe={**recipe["training"], "training_batch_size": 64, "learning_rate": 5e-4},
        updates=20,
        seed=0,
        device="cpu",
        loss_mode="atomic_proposal",
        prior_masks=masks,
        num_atoms=16,
        validation_theta=coords[:64].astype(np.float32),
        validation_x=x[:64],
        validation_masks=masks[:64],
        eval_interval=10,
    )
    assert len(losses) == 20
    assert stats["loss_mode"] == "atomic_proposal"
    assert stats["early_stopping"]["enabled"] is True


def test_shard_merge_and_shared_mixture_config_checks(tmp_path):
    from identification_11d import endpoint_shared as shared
    from identification_11d.endpoint_dataset import build_endpoint_sbi_candidate, build_endpoint_sbi_dataset, save_endpoint_sbi_dataset
    from identification_11d.endpoint_sbi import EndpointRPTCondition
    from identification_11d.startpoint_prior import sample_prior
    from scripts.joule_mj1_endpoint_pool_shard import merge_endpoint_shards, _shard_slice

    assert [_shard_slice(10, i, 3) for i in range(3)] == [(0, 4), (4, 7), (7, 10)]

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    coords, _ = sample_prior(prior_cfg, 12, seed=42)
    cands = [
        build_endpoint_sbi_candidate(
            i, tuple(float(v) for v in coords[i]), prior_config=prior_cfg, proposal_component_id=(0 if i % 3 == 0 else 2)
        )
        for i in range(12)
    ]

    # Build a synthetic NativeEndpointContext backed by a fake Solution via _mock_condition's internals
    from collections import OrderedDict
    neg = {"primary": ["negative electrode"]}
    pos = {"primary": ["positive electrode"]}
    elyte = {"primary": ["negative electrode", "separator", "positive electrode"]}
    pn = {"primary": ["negative electrode"], "secondary": ["negative particle"]}
    pp = {"primary": ["positive electrode"], "secondary": ["positive particle"]}
    defs = [
        ("Discharge capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Throughput capacity [A.h]", 1, 1.0, 0.0, {}),
        ("Negative particle crack length [m]", 5, 2e-8, 0.0, neg),
        ("Loss of lithium due to loss of active material in negative electrode [mol]", 1, 1.0, 0.0, {}),
        ("Negative electrode active material volume fraction", 5, 1.0, 0.0, neg),
        ("Loss of lithium due to loss of active material in positive electrode [mol]", 1, 1.0, 0.0, {}),
        ("Positive electrode active material volume fraction", 5, 1.0, 0.0, pos),
        ("Negative particle concentration [mol.m-3]", 50, 42102.0, 0.0, pn),
        ("Positive particle concentration [mol.m-3]", 50, 50975.0, 0.0, pp),
        ("Porosity times concentration [mol.m-3]", 13, 1200.0, 0.0, elyte),
        ("Negative SEI concentration [mol.m-3]", 5, 33.85, 0.0, neg),
        ("Negative SEI on cracks concentration [mol.m-3]", 5, 33.85, 0.0, neg),
        ("Negative lithium plating concentration [mol.m-3]", 5, 1e-5, 0.0, neg),
        ("Negative dead lithium concentration [mol.m-3]", 5, 1e-5, 0.0, neg),
    ]
    alg_defs = [
        ("Total negative electrode interfacial current density variable [A.m-2]", 5, 1.0, 0.0, neg),
        ("Negative electrode potential [V]", 5, 1.0, 0.0, neg),
        ("Positive electrode potential [V]", 5, 1.0, 4.18, pos),
        ("Electrolyte potential [V]", 13, 1.0, -0.08, elyte),
        ("Current variable [A]", 1, 3.5, 0.0, {}),
    ]
    rhs, alg, slices = [], [], OrderedDict()
    idx = 0
    for name, cnt, sc, rf, dom in defs:
        v = _Var(name, sc, rf, dom); rhs.append(v); slices[v] = [slice(idx, idx + cnt)]; idx += cnt
    for name, cnt, sc, rf, dom in alg_defs:
        v = _Var(name, sc, rf, dom); alg.append(v); slices[v] = [slice(idx, idx + cnt)]; idx += cnt
    model = SimpleNamespace(
        rhs=OrderedDict((v, object()) for v in rhs),
        algebraic=OrderedDict((v, object()) for v in alg),
        y_slices=slices,
        len_rhs=EXPECTED_DIFFERENTIAL_STATE_DIMENSION,
        len_alg=EXPECTED_ALGEBRAIC_STATE_DIMENSION,
        len_rhs_and_alg=EXPECTED_DIFFERENTIAL_STATE_DIMENSION + EXPECTED_ALGEBRAIC_STATE_DIMENSION,
        options={"particle shape": "Fickian diffusion", "thermal": "isothermal"},
        mesh={"negative electrode": _Mesh(5), "separator": _Mesh(3), "positive electrode": _Mesh(5), "negative particle": _Mesh(10), "positive particle": _Mesh(10)},
    )
    raw = np.linspace(0.1, 1.0, model.len_rhs_and_alg, dtype=np.float64)
    fake_last = {
        "Total lithium in negative electrode [mol]": SimpleNamespace(entries=np.array([0.1])),
        "Total lithium in positive electrode [mol]": SimpleNamespace(entries=np.array([0.03])),
        "Total SEI [mol]": SimpleNamespace(entries=np.array([0.0005])),
        "Total SEI on cracks [mol]": SimpleNamespace(entries=np.array([0.001])),
        "Total lithium plating [mol]": SimpleNamespace(entries=np.array([0.0002])),
        "Total dead lithium [mol]": SimpleNamespace(entries=np.array([1e-5])),
        "Total lithium in electrolyte [mol]": SimpleNamespace(entries=np.array([0.004])),
    }
    sol = SimpleNamespace(all_models=[model], all_inputs=[{"accessible_fraction": 0.9}], all_ys=[raw[:, None]], last_state=fake_last)
    solid = SolidLithiumInventory(0.1, 0.03, 0.001, 0.002, 0.0002, 1e-5)
    boundary = AccessibleDomainBoundary(0.9, 0.1, DryoutBoundary(1.0, 1.0, 0.1, 0.01, 0.02, 0.001, 0.002, 1.0), solid)
    handoff = WettedDomainHandoff(0.9, 0.9, 0.01, 0.01, 1.0, solid)
    ctx = NativeEndpointContext(
        cell_id=1, rpt_cycle=200, source_phase=RPT200_PHASE, source_status="pybamm_solution",
        source_member="D", native_solution=sol, boundary=boundary, mechanical_lam_increment_mol=1e-7,
        pending_handoff=handoff, model_time_s=1e5,
        seven_d_log10_values=(-17.0, -4.4, -6.8, -10.3, -16.2, -9.5, -23.8),
        sei_reference_thickness_m=5e-9, soc_zero_anchor_discharge_capacity_ah=None,
        source_state_provenance={"material_volume_porosity_candidate": True, "positive_current_candidate": True},
        source_input_metadata={},
    )
    obs_qv = np.column_stack((np.linspace(0.0, 0.9, 100), np.linspace(0.98, 0.0, 100))).astype(np.float32)
    cond = EndpointRPTCondition(observation_qv=obs_qv, native_context=ctx)

    class _FakeCorrected:
        def __init__(self, inv):
            self.state_kind = "accepted_handoff_then_particle_projection"
            self.delta_particle_lithium_mol = 0.0
            self.inventories_before = dict(inv)
            self.inventories_after = dict(inv)
            self.provenance = {"initialization_semantics": "accepted_handoff_then_particle_projection"}

    inv_totals = {"negative_particles_mol": 0.1, "positive_particles_mol": 0.03, "planar_sei_mol": 0.001, "crack_sei_mol": 0.002, "plated_mol": 0.0002, "dead_mol": 1e-5, "electrolyte_lithium_mol": 0.004}
    import identification_11d.endpoint_dataset as ed
    orig_builder = ed.build_endpoint_corrected_state
    try:
        ed.build_endpoint_corrected_state = lambda *a, **k: _FakeCorrected(inv_totals)
        fake_steps = [
            {"mode": "CC", "discharge_capacity_ah": np.linspace(0.0, 3.0, 60), "terminal_voltage_v": np.linspace(4.18, 2.5, 60)},
            {"mode": "CV", "discharge_capacity_ah": np.linspace(3.0, 3.2, 40), "terminal_voltage_v": np.full(40, 2.5)},
        ]
        from identification_11d.endpoint_dataset import EndpointSbiProgressLedger
        for s_idx, (lo, hi) in enumerate([(0, 6), (6, 12)]):
            shard_dir = tmp_path / "shards" / "cccv_c1_200" / f"shard_{s_idx}"
            shard_dir.mkdir(parents=True, exist_ok=True)
            ds_dir = shard_dir / "dataset"
            ledger = EndpointSbiProgressLedger(ds_dir) if s_idx == 0 else None
            ds = build_endpoint_sbi_dataset(
                cond,
                cands[lo:hi],
                prior_config=prior_cfg,
                forward_factory=lambda _c: object(),
                runner=lambda _r: {"status": "completed", "step_results": fake_steps, "diagnostics": {"initialization_semantics": "accepted_handoff_then_particle_projection"}},
                accessible_fraction=0.9,
                rpt_cycle=200,
                split_seed=7001,
                progress_ledger=ledger,
            )
            save_endpoint_sbi_dataset(ds, ds_dir)
            if ledger is not None:
                (ds_dir / "smoke_summary.json").write_text(json.dumps({
                    "status": "completed",
                    "candidate_count_requested": 6,
                    "candidate_count_generated": 6,
                    "success_count": ds.success_count,
                    "attempts": [{"candidate_id": int(a["candidate_id"]), "status": str(a["status"])} for a in ds.attempts],
                }), encoding="utf-8")
                ledger.publish_verified(expected_candidate_count=6)
            (shard_dir / "shard_done.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
    finally:
        ed.build_endpoint_corrected_state = orig_builder

    ckpt_file = tmp_path / "endpoint_checkpoint.json"
    ckpt_file.write_text("{}", encoding="utf-8")
    spec_7d_path = results_root() / "7D/interval_posterior/formal_seed7_corrected/selection/candidate_specs/cell_1_rpt_100_200_draw_0.json"
    spec_7d = json.loads(spec_7d_path.read_text(encoding="utf-8"))
    manifest = {"num_shards": 2, "mixture_tiers": [[None, 0.2], [4.14, 0.3], [4.175, 0.5]]}
    entry = {
        "slug": "cccv_c1_200",
        "pool_subdir": "cccv_c1_200",
        "cell_id": 1,
        "start_rpt_cycle": 100,
        "target_rpt_cycle": 200,
        "candidate_count": 12,
        "prior_seed": 7001,
        "protocol_code": spec_7d["protocol_code"],
        "protocol_history": spec_7d["protocol_history"],
        "checkpoint_path": str(ckpt_file),
        "source_7d_spec_path": str(spec_7d_path),
    }
    res = merge_endpoint_shards(
        manifest=manifest,
        entry=entry,
        num_shards=2,
        shards_root=tmp_path / "shards",
        pools_root=tmp_path / "pools",
    )
    assert res["success_count"] == 12
    pool_dir = tmp_path / "pools" / "cccv_c1_200"
    summary = json.loads((pool_dir / "smoke_summary.json").read_text(encoding="utf-8"))
    cfg_ablation = {
        "experiment": shared.EXPERIMENT_ABLATION,
        "scope": {"attempts_per_endpoint": 12, "candidate_seed_base": 7000, "candidate_seed_policy": "1000 + cell_id"},
        "condition_projection": {
            "mode": "svd",
            "rank": 8,
            "whiten": True,
            "excluded_field_names": ["native_differential_state.Discharge capacity [A.h][0]"],
        },
    }
    entry_cfg = {
        **entry,
        "source_7d_role": spec_7d["candidate_role"],
        "source_7d_draw_index": spec_7d["draw_index"],
    }
    checked = shared._check_sampling_summary(summary, entry_cfg, 12, 7000, config=cfg_ablation)
    assert checked["sampling_mode"] == "p_phys_ocv_mixture"
    proj_cfg = shared._condition_projection_settings(cfg_ablation)
    assert proj_cfg["excluded_field_names"] == ["native_differential_state.Discharge capacity [A.h][0]"]


def test_mj1_ocv_torch_and_proposal_cv_and_iw_losses(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from configs.cell_specs import lg_mj1_spec as mj1
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_dataset import sample_p_phys_ocv_mixture
    from identification_11d.endpoint_shared import (
        _augment_condition_batch,
        _compute_query_focus_weights,
        _mj1_ocv_torch,
        _p_phys_mixture_ratio_np,
        _p_phys_mixture_ratio_torch,
        train_shared_flow_updates,
    )
    from identification_11d.endpoint_train import build_endpoint_estimator_spec, load_registered_training_recipe
    from identification_11d.endpoint_training import PROJECTED_NATIVE_CONDITION_SCHEMA
    from identification_11d.startpoint_posterior import build_estimator, build_prior
    from identification_11d.startpoint_prior import domain_diagnostics, validate_prior

    prior_cfg = load_prior_config(ROOT / "configs/sbi_0p1c_prior.json")
    samples, _, _ = sample_p_phys_ocv_mixture(prior_cfg, 24, seed=42)
    diag = domain_diagnostics(samples, prior_cfg)
    assert diag["valid"].all()

    th_t = torch.tensor(samples, dtype=torch.float32)
    ocv_t = _mj1_ocv_torch(th_t[:, 9], th_t[:, 10]).numpy()
    np.testing.assert_allclose(ocv_t, diag["ocv_v"], atol=1e-5, rtol=0.0)

    bounds_t = torch.tensor(validate_prior(prior_cfg), dtype=torch.float32)
    mixture_spec = {
        "tiers": [
            {"component_id": 0, "ocv_floor_v": None, "weight": 0.2, "relative_acceptance": 1.0},
            {"component_id": 1, "ocv_floor_v": 4.14, "weight": 0.3, "relative_acceptance": 0.15},
            {"component_id": 2, "ocv_floor_v": 4.175, "weight": 0.5, "relative_acceptance": 0.05},
        ]
    }
    ratios_t = _p_phys_mixture_ratio_torch(
        th_t,
        bounds_t=bounds_t,
        epse_n=float(mj1.EPSE_N),
        epse_p=float(mj1.EPSE_P),
        v_lb=float(mj1.V_CUT_LB),
        v_ub=float(mj1.V_CUT_UB),
        mixture_spec=mixture_spec,
    ).numpy()
    ratios_np = _p_phys_mixture_ratio_np(diag["ocv_v"], mixture_spec)
    np.testing.assert_allclose(ratios_t, ratios_np, atol=1e-5)

    oob = th_t[:2].clone()
    oob[0, 0] = -100.0
    oob[1, 7] = 0.99
    oob_r = _p_phys_mixture_ratio_torch(
        oob,
        bounds_t=bounds_t,
        epse_n=float(mj1.EPSE_N),
        epse_p=float(mj1.EPSE_P),
        v_lb=float(mj1.V_CUT_LB),
        v_ub=float(mj1.V_CUT_UB),
        mixture_spec=mixture_spec,
    ).numpy()
    assert np.all(oob_r == 0.0)

    # Check V-curve perturbation never alters Q channel (even indices 0..198)
    x_dummy = torch.zeros((4, 210), dtype=torch.float32)
    x_dummy[:, 0:200:2] = 0.88
    x_dummy[:, 1:200:2] = 0.95
    gen = torch.Generator(device="cpu").manual_seed(11)
    _, x_aug = _augment_condition_batch(
        (th_t[:4], x_dummy),
        aug_generator=gen,
        condition_noise_std=0.05,
        condition_dropout_prob=0.0,
        v_curve_offset_std=0.02,
        v_curve_point_noise_std=0.01,
    )
    assert torch.allclose(x_aug[:, 0:200:2], x_dummy[:, 0:200:2])
    assert not torch.allclose(x_aug[:, 1:200:2], x_dummy[:, 1:200:2])

    # Multiscale dual-stream build/save/load + proposal_cv & importance_weighted training smoke
    recipe = load_registered_training_recipe(ROOT / "configs/sbi_0p1c_posterior.json")
    flow_base = {
        **recipe["flow"],
        "hidden_features": 32,
        "num_transforms": 2,
        "num_bins": 4,
        "embedding": {
            "kind": "endpoint_dual_stream",
            "input_dim": 200,
            "output_dim": 16,
            "q_hidden": 16,
            "v_hidden": 16,
            "cond_hidden": 16,
            "v_dropout": 0.0,
            "cond_dropout": 0.1,
            "multiscale_scalars": True,
        },
    }
    spec = build_endpoint_estimator_spec(
        flow_base,
        prior_config=prior_cfg,
        condition_dim=10,
        condition_feature_names=[f"c{i}" for i in range(10)],
        condition_feature_units=["1"] * 10,
        condition_blocks=[{"name": "proj", "dimension": 10, "start": 0, "stop": 10}],
        condition_schema=PROJECTED_NATIVE_CONDITION_SCHEMA,
    )
    rng = np.random.default_rng(7)
    x_mat = rng.normal(size=(24, 210)).astype(np.float32)
    x_mat[:, 198] = 0.88
    x_mat[:, 1] = 0.99
    fw = _compute_query_focus_weights(x_mat, {"q_min_ah": 2.6, "v0_min_v": 4.14, "high_weight": 5.0, "low_weight": 1.0})
    assert np.all(fw == 5.0)
    prior = build_prior(prior_cfg, "cpu")
    net_cv, losses_cv, stats_cv = train_shared_flow_updates(
        spec,
        prior,
        samples[:16].astype(np.float32),
        x_mat[:16],
        training_recipe={**recipe["training"], "training_batch_size": 8, "learning_rate": 5e-4, "clip_max_norm": 5.0},
        updates=3,
        seed=0,
        device="cpu",
        loss_mode="proposal_cv",
        sample_weights=fw[:16],
        proposal_cv_ctx={
            "prior_bounds_t": bounds_t,
            "epse_n": float(mj1.EPSE_N),
            "epse_p": float(mj1.EPSE_P),
            "v_lb": float(mj1.V_CUT_LB),
            "v_ub": float(mj1.V_CUT_UB),
            "mixture_spec": mixture_spec,
            "cv_samples": 4,
        },
        validation_theta=samples[16:].astype(np.float32),
        validation_x=x_mat[16:],
        validation_weights=fw[16:],
        eval_interval=2,
    )
    assert len(losses_cv) == 3 and all(np.isfinite(losses_cv))
    assert stats_cv["loss_mode"] == "proposal_cv"
    assert "early_stopping" in stats_cv and np.isfinite(stats_cv["early_stopping"]["best_internal_val_nll"])

    ckpt_p = tmp_path / "net_cv.pt"
    torch.save(net_cv.state_dict(), ckpt_p)
    rebuilt = build_estimator(spec, device="cpu")
    rebuilt.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
    assert isinstance(rebuilt, type(net_cv))

    _, losses_iw, stats_iw = train_shared_flow_updates(
        spec,
        prior,
        samples[:16].astype(np.float32),
        x_mat[:16],
        training_recipe={**recipe["training"], "training_batch_size": 8, "learning_rate": 5e-4, "clip_max_norm": 5.0},
        updates=3,
        seed=0,
        device="cpu",
        loss_mode="importance_weighted",
        sample_weights=(fw[:16] / ratios_np[:16]).astype(np.float32),
        v_curve_offset_std=0.01,
        validation_theta=samples[16:].astype(np.float32),
        validation_x=x_mat[16:],
        validation_weights=(fw[16:] / ratios_np[16:]).astype(np.float32),
        eval_interval=2,
    )
    assert len(losses_iw) == 3 and all(np.isfinite(losses_iw))
    assert stats_iw["loss_mode"] == "importance_weighted"


def test_stoich_mixture_sampling_and_combined_ratio_and_extra_pools(tmp_path):
    from configs.cell_specs import lg_mj1_spec as mj1
    from identification_11d.endpoint_dataset import (
        _mj1_stoich_capacities_np,
        sample_p_phys_stoich_mixture,
    )
    from identification_11d.endpoint_shared import (
        _build_combined_mixture_spec,
        _p_phys_mixture_ratio_np,
        _p_phys_mixture_ratio_torch,
    )
    from identification_11d.startpoint_prior import validate_prior

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    bounds = validate_prior(prior_cfg)
    tiers = (
        {"ocv_floor_v": 4.145, "qn_bounds_ah": [2.85, 3.65], "qp_bounds_ah": [2.80, 3.60], "weight": 0.35},
        {"ocv_floor_v": 4.155, "qn_bounds_ah": [3.08, 3.46], "qp_bounds_ah": [3.04, 3.48], "weight": 0.65},
    )
    coords, comp_ids, report = sample_p_phys_stoich_mixture(
        prior_cfg, 32, seed=123, tiers=tiers
    )
    assert coords.shape == (32, 11)
    assert report["sampling"] == "stoich_mixture_importance_within_physical_prior_domain"
    assert report["solver_success_conditioned"] is False
    diag = domain_diagnostics(coords, prior_cfg)
    assert bool(diag["valid"].all())
    qn, qp = _mj1_stoich_capacities_np(coords)
    for row_i, cid in enumerate(comp_ids):
        spec = tiers[int(cid)]
        assert diag["ocv_v"][row_i] >= spec["ocv_floor_v"]
        assert spec["qn_bounds_ah"][0] <= qn[row_i] <= spec["qn_bounds_ah"][1]
        assert spec["qp_bounds_ah"][0] <= qp[row_i] <= spec["qp_bounds_ah"][1]

    # Verify combined (R1 + R2) mixture_spec and exact NP <-> Torch ratio agreement
    r1_sampling = {
        "sampling_mode": "p_phys_ocv_mixture",
        "candidate_count_requested": 1200,
        "mixture_components": [
            {"component_id": 0, "ocv_floor_v": None, "weight": 0.2, "proposals_drawn": 2000, "accepted_count": 1000},
            {"component_id": 1, "ocv_floor_v": 4.14, "weight": 0.3, "proposals_drawn": 5000, "accepted_count": 370},
            {"component_id": 2, "ocv_floor_v": 4.175, "weight": 0.5, "proposals_drawn": 20000, "accepted_count": 500},
        ],
    }
    r2_sampling = {
        "sampling_mode": "p_phys_stoich_mixture",
        "candidate_count_requested": 1200,
        "mixture_components": report["components"],
    }
    mixture_spec = _build_combined_mixture_spec([[r1_sampling, r2_sampling]])
    assert mixture_spec is not None
    assert np.isclose(sum(float(t["weight"]) for t in mixture_spec["tiers"]), 1.0, atol=1e-6)
    bounds_t = torch.as_tensor(bounds, dtype=torch.float32)
    r_np = _p_phys_mixture_ratio_np(diag["ocv_v"], mixture_spec, theta=coords)
    r_tc = _p_phys_mixture_ratio_torch(
        torch.as_tensor(coords, dtype=torch.float32),
        bounds_t=bounds_t,
        epse_n=float(mj1.EPSE_N),
        epse_p=float(mj1.EPSE_P),
        v_lb=float(mj1.V_CUT_LB),
        v_ub=float(mj1.V_CUT_UB),
        mixture_spec=mixture_spec,
    ).numpy()
    assert np.allclose(r_np, r_tc, rtol=1e-4, atol=1e-4)


def test_deterministic_endpoint_seed_uses_stable_sha256_coordinates():
    import hashlib

    from identification_11d.endpoint_evaluation import deterministic_endpoint_seed

    expected = int.from_bytes(
        hashlib.sha256(b"joule_mj1:cell=8:rpt=200:base_seed=17").digest()[:4], "big"
    ) & 0x7FFFFFFF
    assert deterministic_endpoint_seed(cell_id=8, rpt_cycle=200, base_seed=17) == expected
    assert deterministic_endpoint_seed(cell_id=8, rpt_cycle=200, base_seed=17) == expected
    assert deterministic_endpoint_seed(cell_id=8, rpt_cycle=300, base_seed=17) != expected
    assert deterministic_endpoint_seed(cell_id=21, rpt_cycle=200, base_seed=17) != expected

    from cccv_simulation.endpoint_target import _effective_eleven_d_seed

    assert _effective_eleven_d_seed(
        base_seed=17, seed_mode="per_endpoint_hash", cell_id=8, rpt_cycle=200
    ) == expected
    assert _effective_eleven_d_seed(
        base_seed=17, seed_mode="fixed", cell_id=8, rpt_cycle=200
    ) == 17
    with pytest.raises(ValueError, match="eleven_d_seed_mode"):
        _effective_eleven_d_seed(
            base_seed=17, seed_mode="unsupported", cell_id=8, rpt_cycle=200
        )


def test_select_in_domain_medoid_keeps_a_particle_in_a_nonconvex_u_domain(monkeypatch):
    from identification_11d import endpoint_evaluation

    prior_cfg = {
        "prior": {
            "parameters": [{"low": 0.0, "high": 1.0} for _ in range(11)],
        }
    }
    draws = np.full((7, 11), 0.5, dtype=np.float64)
    draws[:, :2] = np.asarray(
        [
            [0.1, 0.1], [0.1, 0.5], [0.1, 0.9], [0.5, 0.1],
            [0.9, 0.1], [0.9, 0.5], [0.9, 0.9],
        ]
    )

    def u_domain_mask(values, _config):
        return (values[:, 0] <= 0.15) | (values[:, 0] >= 0.85) | (values[:, 1] <= 0.15)

    monkeypatch.setattr(endpoint_evaluation, "physical_domain_mask", u_domain_mask)
    coordinate_mean = draws.mean(axis=0)
    assert not u_domain_mask(coordinate_mean[None, :], prior_cfg)[0]

    selected, selected_index, report = endpoint_evaluation.select_in_domain_medoid(
        draws, prior_config=prior_cfg
    )
    assert selected_index == 3
    assert np.array_equal(selected, draws[selected_index])
    assert report == {
        "selection_rule": "prior_box_standardized_l2_medoid",
        "candidate_count": 7,
        "selected_index": 3,
        "mean_l2_distance_normalized": pytest.approx(0.53146075),
    }

    invalid_draws = np.vstack((draws, coordinate_mean))
    with pytest.raises(ValueError, match="physical domain"):
        endpoint_evaluation.select_in_domain_medoid(invalid_draws, prior_config=prior_cfg)


def test_conditional_11d_medoid_uses_hashed_endpoint_seed_and_reports_selection(tmp_path):
    from identification_11d.endpoint_condition import (
        extract_endpoint_native_condition,
        fit_endpoint_condition_scaler,
    )
    from identification_11d.endpoint_evaluation import (
        deterministic_endpoint_seed,
        select_in_domain_medoid,
    )
    from identification_11d.endpoint_shared import infer_endpoint_conditional_11d
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    valid_draws, _ = sample_prior(prior_cfg, 4, seed=42)
    contexts = (
        _context(cell_id=8, rpt_cycle=200, state_offset=0.1),
        _context(cell_id=21, rpt_cycle=200, state_offset=0.2),
    )
    scaler = fit_endpoint_condition_scaler(
        [extract_endpoint_native_condition(context) for context in contexts],
        training_cell_ids=[8, 21],
        near_constant_std_threshold=1e-10,
    )
    model_dir = tmp_path / "conditional_model"
    model_dir.mkdir()
    scaler_dict = scaler.to_dict()
    cond_dim = int(scaler_dict["condition_dimension"])
    (model_dir / "estimator_spec.json").write_text(
        json.dumps(
            {
                "observation_dim": 200 + cond_dim,
                "condition_dim": cond_dim,
                "condition_scaler": scaler_dict,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="seed_mode"):
        infer_endpoint_conditional_11d(
            context=contexts[0],
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            model_dir=model_dir,
            prior_config=prior_cfg,
            seed_mode="unsupported",
        )

    calls = []

    def draw_sampler(_posterior, _observation, **kwargs):
        calls.append(kwargs)
        return valid_draws, {"status": "bounded_rejection_complete"}

    out = infer_endpoint_conditional_11d(
        context=contexts[0],
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=model_dir,
        prior_config=prior_cfg,
        mode="in_domain_medoid",
        draw_count=4,
        seed=17,
        seed_mode="per_endpoint_hash",
        posterior_loader=lambda *args, **kwargs: object(),
        draw_sampler=draw_sampler,
    )

    effective_seed = deterministic_endpoint_seed(cell_id=8, rpt_cycle=200, base_seed=17)
    expected_coords, expected_index, expected_report = select_in_domain_medoid(
        valid_draws, prior_config=prior_cfg
    )
    assert len(calls) == 1
    assert calls[0]["count"] == 4
    assert calls[0]["seed"] == effective_seed
    assert out["summary_role"] == "bounded_posterior_in_domain_medoid"
    assert out["sampling_coordinates_11d"] == pytest.approx(expected_coords.tolist())
    assert out["draw_index"] == expected_index
    assert out["medoid_report"] == expected_report
    assert out["effective_seed"] == effective_seed
    assert out["seed_mode"] == "per_endpoint_hash"


def test_snapshot_11d_medoid_selects_only_a_bounded_particle(tmp_path):
    from identification_11d.endpoint_evaluation import select_in_domain_medoid
    from identification_11d.endpoint_shared import infer_snapshot_11d_from_qv
    from identification_11d.startpoint_prior import sample_prior

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    valid_draws, _ = sample_prior(prior_cfg, 4, seed=91)

    class _Posterior:
        leakage = 0.0

        def sample(self, sample_shape, x=None, **kwargs):
            assert tuple(sample_shape) == (4,)
            return torch.as_tensor(valid_draws)

    expected_coords, expected_index, expected_report = select_in_domain_medoid(
        valid_draws, prior_config=prior_cfg
    )
    out = infer_snapshot_11d_from_qv(
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=tmp_path / "snapshot_model",
        prior_config=prior_cfg,
        mode="in_domain_medoid",
        draw_count=4,
        seed=23,
        posterior_loader=lambda *args, **kwargs: _Posterior(),
    )
    assert out["summary_role"] == "bounded_posterior_in_domain_medoid"
    assert out["sampling_coordinates_11d"] == pytest.approx(expected_coords.tolist())
    assert out["draw_index"] == expected_index
    assert out["medoid_report"] == expected_report
    assert out["effective_seed"] == 23
    assert out["seed_mode"] == "fixed"


def test_development_selectors_match_candidate_distances_and_reject_invalid_tail():
    from identification_11d.endpoint_evaluation import (
        select_capacity_weighted_medoid,
        select_density_top_half_medoid,
        select_in_domain_medoid,
    )
    from identification_11d.startpoint_prior import sample_prior

    prior = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    draws, _ = sample_prior(prior, 64, seed=1)
    scores = np.tile([2.0, 1.0], 32)
    expected = 2 * select_in_domain_medoid(draws[::2], prior_config=prior)[1]
    widths = np.array([p["high"] - p["low"] for p in prior["prior"]["parameters"]])
    qhat = np.linspace(2, 3, 64) ** 2 / 3
    combined = np.column_stack((draws / widths, qhat / 0.005))
    q_index = np.argmin([np.linalg.norm(combined - row, axis=1).sum() for row in combined])
    for selector, values, idx in (
        (select_density_top_half_medoid, scores, expected),
        (select_capacity_weighted_medoid, qhat, q_index),
    ):
        for _ in range(2):
            point, actual, report = selector(draws, values, prior_config=prior)
            assert actual == report["selected_index"] == idx
            np.testing.assert_array_equal(point, draws[idx])
        invalid = draws.copy()
        invalid[-1, -1] = 99
        with pytest.raises(ValueError, match="physical domain"):
            selector(invalid, values, prior_config=prior)


def test_conditional_11d_capacity_weighted_medoid_matches_selector(tmp_path):
    import hashlib
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from identification_11d.endpoint_evaluation import (
        capacity_features,
        deterministic_endpoint_seed,
        select_capacity_weighted_medoid,
    )
    from identification_11d.endpoint_shared import infer_endpoint_conditional_11d
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    valid_draws, _ = sample_prior(prior_cfg, 6, seed=97)
    contexts = (
        _context(cell_id=8, rpt_cycle=200, state_offset=0.1),
        _context(cell_id=9, rpt_cycle=200, state_offset=0.2),
    )
    scaler = fit_endpoint_condition_scaler(
        [
            extract_endpoint_native_condition(c, allowed_source_phases=(RPT200_PHASE,))
            for c in contexts
        ],
        training_cell_ids=[8, 9],
        near_constant_std_threshold=1e-10,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    scaler_dict = scaler.to_dict()
    cond_dim = int(scaler_dict["condition_dimension"])
    (model_dir / "estimator_spec.json").write_text(
        json.dumps(
            {
                "observation_dim": 200 + cond_dim,
                "condition_dim": cond_dim,
                "condition_scaler": scaler_dict,
            }
        ),
        encoding="utf-8",
    )

    x_train = capacity_features(valid_draws, contexts[0].boundary.accessible_fraction)
    y_train = np.linspace(3.0, 3.3, len(valid_draws))
    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=1, random_state=0),
    )
    est.fit(x_train, y_train)
    surrogate_path = tmp_path / "dev24.joblib"
    joblib.dump(est, surrogate_path)
    sha256 = hashlib.sha256(surrogate_path.read_bytes()).hexdigest()
    surrogate_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [8, 9],
                "feature_schema": "baseline_14d",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
                "surrogate_sha256": sha256,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="capacity_surrogate_path"):
        infer_endpoint_conditional_11d(
            context=contexts[0],
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            model_dir=model_dir,
            prior_config=prior_cfg,
            mode="capacity_weighted_medoid",
        )

    out = infer_endpoint_conditional_11d(
        context=contexts[0],
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=model_dir,
        prior_config=prior_cfg,
        mode="capacity_weighted_medoid",
        draw_count=6,
        seed=0,
        seed_mode="per_endpoint_hash",
        capacity_surrogate_path=surrogate_path,
        posterior_loader=lambda *args, **kwargs: object(),
        draw_sampler=lambda *_a, **_kw: (valid_draws, {"status": "bounded_rejection_complete"}),
    )
    predicted = est.predict(capacity_features(valid_draws, contexts[0].boundary.accessible_fraction))
    expected_coords, expected_idx, expected_report = select_capacity_weighted_medoid(
        valid_draws, predicted, prior_config=prior_cfg
    )
    assert out["summary_role"] == "bounded_posterior_capacity_weighted_medoid"
    assert out["draw_index"] == expected_idx
    assert out["sampling_coordinates_11d"] == pytest.approx(expected_coords.tolist())
    assert out["medoid_report"] == expected_report
    assert out["effective_seed"] == deterministic_endpoint_seed(cell_id=8, rpt_cycle=200, base_seed=0)
    assert out["capacity_surrogate_path"] == str(surrogate_path.resolve())
    assert out["selector_identity"] == {
        "eleven_d_mode": "capacity_weighted_medoid",
        "feature_schema": "baseline_14d",
        "surrogate_sha256": sha256,
        "surrogate_path": str(surrogate_path.resolve()),
    }


def test_layer2_qeq_analytical_window_roots_infeasible_flags_and_features():
    from configs.cell_specs import lg_mj1_spec as mj1
    from identification_11d.layer2_qeq import (
        build_layer2_feature_matrix,
        compute_quasi_static_capacity_window,
    )

    # Row 0: nominal feasible particle in [2.5, 4.2] V
    # Row 1: anode-limited particle (low theta_n_init, hits theta_n=0 before 2.5V)
    # Row 2: cathode-excess / low-anode-capacity particle (hits theta_n=0 with OCV > 4.2V)
    theta = np.array(
        [
            [-14.0, -14.0, -5.0, -5.0, 1.0, 1.0, -3.0, 0.65, 0.60, 0.80, 0.20],
            [-14.0, -14.0, -5.0, -5.0, 1.0, 1.0, -3.0, 0.45, 0.70, 0.48, 0.20],
            [-14.0, -14.0, -5.0, -5.0, 1.0, 1.0, -3.0, 0.15, 0.90, 0.10, 0.02],
        ],
        dtype=np.float64,
    )
    fraction = 0.95
    win = compute_quasi_static_capacity_window(theta, fraction)
    expected_cn = mj1.FARADAY * fraction * mj1.AREA * mj1.L_N * theta[:, 7] * mj1.CS_MAX_N / 3600.0
    expected_cp = mj1.FARADAY * fraction * mj1.AREA * mj1.L_P * theta[:, 8] * mj1.CS_MAX_P / 3600.0
    np.testing.assert_allclose(win["c_n_ah"], expected_cn)
    np.testing.assert_allclose(win["c_p_ah"], expected_cp)

    # Row 0 should have both 4.2V and 2.5V roots inside stoichiometric bounds
    assert bool(win["both_roots_feasible"][0]) is True
    assert win["margin_42_v"][0] >= 0.0
    assert win["margin_25_v"][0] >= 0.0
    assert np.isfinite(win["q_eq_raw_ah"][0]) and win["q_eq_raw_ah"][0] > 2.5

    # Row 1 has low anode capacity -> anode depletes before OCV drops to 2.5V
    assert bool(win["root_25_feasible"][1]) is False
    assert win["margin_25_v"][1] < 0.0
    assert np.isnan(win["q_25_raw_ah"][1])
    assert np.isfinite(win["q_eq_bounded_ah"][1])

    # Row 2 hits theta_n=0 while V_OCV > 4.2V -> neither 4.2V nor 2.5V root is feasible
    assert bool(win["root_42_feasible"][2]) is False
    assert bool(win["root_25_feasible"][2]) is False
    assert win["margin_42_v"][2] >= 0.0
    assert win["margin_25_v"][2] < 0.0
    assert np.isnan(win["q_42_raw_ah"][2])
    assert np.isfinite(win["q_eq_bounded_ah"][2])

    summary = {
        "accessible_fraction": fraction,
        "l_sei_m": 10e-9,
        "l_sei_ratio_5nm": 2.0,
        "eps_e_n": 0.26,
        "eps_e_p": 0.36,
        "negative": {
            "eps_native_mean": 0.65,
            "eps_native_max": 0.66,
            "c_native_mean": 28000.0,
            "c_native_min": 25000.0,
            "c_native_max": 32000.0,
            "delta_theta_surf_mean": 0.005,
            "c_axial_std": 500.0,
        },
        "positive": {
            "eps_native_mean": 0.56,
            "eps_native_max": 0.57,
            "c_native_mean": 9500.0,
            "c_native_min": 9400.0,
            "c_native_max": 9600.0,
            "delta_theta_surf_mean": -0.001,
            "c_axial_std": 50.0,
        },
    }
    x_phys = build_layer2_feature_matrix(theta, summary, feature_set="qeq_local_phys", qeq_window=win)
    x_comp = build_layer2_feature_matrix(theta, summary, feature_set="qeq_local_compact", qeq_window=win)
    assert x_phys.shape == (3, 41)
    assert x_comp.shape == (3, 27)
    assert np.isfinite(x_phys).all()
    assert np.isfinite(x_comp).all()


def test_surrogate_loader_rejects_bare_dummy_missing_sidecar_sha_mismatch_and_leakage(tmp_path):
    import hashlib
    import joblib
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from identification_11d.endpoint_shared import (
        infer_endpoint_conditional_11d,
        load_validated_capacity_surrogate,
    )
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    # 1. Bare DummyRegressor joblib must be rejected.
    dummy = DummyRegressor(strategy="mean").fit(np.zeros((4, 14)), np.full(4, 3.1))
    dummy_path = tmp_path / "bare_dummy.joblib"
    joblib.dump(dummy, dummy_path)
    with pytest.raises(ValueError, match="sidecar|DummyRegressor|provenance"):
        load_validated_capacity_surrogate(dummy_path)

    # Even with a valid-looking sidecar, DummyRegressor itself must be rejected.
    dummy_sha = hashlib.sha256(dummy_path.read_bytes()).hexdigest()
    dummy_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [8, 9],
                "feature_schema": "baseline_14d",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "surrogate_sha256": dummy_sha,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="DummyRegressor"):
        load_validated_capacity_surrogate(dummy_path)

    # 2. Missing sidecar / tampered sha256 / unknown schema / val-cell leakage must fail closed.
    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=1, random_state=0),
    )
    est.fit(np.random.default_rng(1).normal(size=(4, 41)), np.zeros(4))
    valid_path = tmp_path / "model.joblib"
    joblib.dump(est, valid_path)
    with pytest.raises(ValueError, match="sidecar"):
        load_validated_capacity_surrogate(valid_path)

    real_sha = hashlib.sha256(valid_path.read_bytes()).hexdigest()
    base_meta = {
        "train_cells": [8, 9],
        "feature_schema": "qeq_local_phys",
        "feature_dim": 41,
        "prediction_target": "Q_P2D - Q_eq_bounded",
        "zero_validation_leakage": True,
        "zero_test_leakage": True,
        "validation_overlap_count": 0,
        "test_overlap_count": 0,
        "surrogate_sha256": real_sha,
    }
    bad_cases = [
        ("sha_mismatch", {**base_meta, "surrogate_sha256": "0" * 64}),
        ("missing_sha", {k: v for k, v in base_meta.items() if k != "surrogate_sha256"}),
        ("unknown_schema", {**base_meta, "feature_schema": "mystery_99d"}),
        ("wrong_feature_dim", {**base_meta, "feature_dim": 14}),
        ("wrong_prediction_target", {**base_meta, "prediction_target": "Q_P2D"}),
        ("missing_prediction_target", {k: v for k, v in base_meta.items() if k != "prediction_target"}),
        ("val_leakage_flag", {**base_meta, "zero_validation_leakage": False}),
        ("val_cell_in_train", {**base_meta, "train_cells": [5, 8, 9]}),
        ("test_cell_in_train", {**base_meta, "train_cells": [8, 9, 22]}),
    ]
    for _label, meta in bad_cases:
        valid_path.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ValueError):
            load_validated_capacity_surrogate(valid_path)

    # Also verify baseline_14d rejects residual prediction_target declaration.
    est14 = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=1, random_state=0),
    )
    est14.fit(np.random.default_rng(2).normal(size=(4, 14)), np.zeros(4))
    p14 = tmp_path / "model14.joblib"
    joblib.dump(est14, p14)
    sha14 = hashlib.sha256(p14.read_bytes()).hexdigest()
    p14.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [8, 9],
                "feature_schema": "baseline_14d",
                "feature_dim": 14,
                "prediction_target": "Q_P2D - Q_eq_bounded",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
                "surrogate_sha256": sha14,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prediction_target"):
        load_validated_capacity_surrogate(p14)

    # Also verify infer_endpoint_conditional_11d rejects bare DummyRegressor before sampling.
    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    contexts = (
        _context(cell_id=8, rpt_cycle=200, state_offset=0.1),
        _context(cell_id=9, rpt_cycle=200, state_offset=0.2),
    )
    ctx = contexts[0]
    scaler = fit_endpoint_condition_scaler(
        [
            extract_endpoint_native_condition(c, allowed_source_phases=(RPT200_PHASE,))
            for c in contexts
        ],
        training_cell_ids=[8, 9],
        near_constant_std_threshold=1e-10,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sd = scaler.to_dict()
    (model_dir / "estimator_spec.json").write_text(
        json.dumps(
            {
                "observation_dim": 200 + int(sd["condition_dimension"]),
                "condition_dim": int(sd["condition_dimension"]),
                "condition_scaler": sd,
            }
        ),
        encoding="utf-8",
    )
    valid_draws, _ = sample_prior(prior_cfg, 4, seed=11)
    with pytest.raises(ValueError):
        infer_endpoint_conditional_11d(
            context=ctx,
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            model_dir=model_dir,
            prior_config=prior_cfg,
            mode="capacity_weighted_medoid",
            draw_count=4,
            capacity_surrogate_path=dummy_path,
            posterior_loader=lambda *a, **k: object(),
            draw_sampler=lambda *a, **k: (valid_draws, {"status": "bounded_rejection_complete"}),
        )


def test_conditional_11d_qeq_local_phys_residual_inference_and_selector_identity(tmp_path):
    import hashlib
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from types import SimpleNamespace
    from identification_11d.endpoint_evaluation import select_capacity_weighted_medoid
    from identification_11d.endpoint_shared import infer_endpoint_conditional_11d
    from identification_11d.layer2_qeq import (
        build_layer2_feature_matrix,
        compute_quasi_static_capacity_window,
        extract_context_local_summary,
    )
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    prior_cfg = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    valid_draws, _ = sample_prior(prior_cfg, 8, seed=101)
    contexts = (
        _context(cell_id=8, rpt_cycle=200, state_offset=0.1),
        _context(cell_id=9, rpt_cycle=200, state_offset=0.2),
    )
    ctx = contexts[0]
    sol = ctx.native_solution
    model = sol.all_models[-1]
    for submesh in model.mesh.values():
        submesh.d_edges = np.diff(submesh.edges)
    y0 = sol.all_ys[-1].copy()
    for var, slices in model.y_slices.items():
        if var.name == "Negative electrode active material volume fraction":
            y0[slices[0], 0] = 0.65
        elif var.name == "Positive electrode active material volume fraction":
            y0[slices[0], 0] = 0.56
    sol.all_ys = [y0]
    sol.last_state = {
        "X-averaged negative SEI thickness [m]": SimpleNamespace(data=np.array([10e-9])),
        "X-averaged negative electrode porosity": SimpleNamespace(data=np.array([0.26])),
        "X-averaged positive electrode porosity": SimpleNamespace(data=np.array([0.36])),
    }
    scaler = fit_endpoint_condition_scaler(
        [
            extract_endpoint_native_condition(c, allowed_source_phases=(RPT200_PHASE,))
            for c in contexts
        ],
        training_cell_ids=[8, 9],
        near_constant_std_threshold=1e-10,
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    sd = scaler.to_dict()
    (model_dir / "estimator_spec.json").write_text(
        json.dumps(
            {
                "observation_dim": 200 + int(sd["condition_dimension"]),
                "condition_dim": int(sd["condition_dimension"]),
                "condition_scaler": sd,
            }
        ),
        encoding="utf-8",
    )

    ckpt_summary = extract_context_local_summary(ctx)
    qeq_win = compute_quasi_static_capacity_window(valid_draws, ckpt_summary["accessible_fraction"])
    x41 = build_layer2_feature_matrix(
        valid_draws, ckpt_summary, feature_set="qeq_local_phys", qeq_window=qeq_win
    )
    assert x41.shape == (8, 41)
    y_res = np.linspace(-0.08, -0.02, 8)
    est = make_pipeline(
        StandardScaler(),
        HistGradientBoostingRegressor(max_iter=10, min_samples_leaf=1, random_state=0),
    )
    est.fit(x41, y_res)
    surr_path = tmp_path / "dev24_layer2_qeq_local_phys_cell_equal.joblib"
    joblib.dump(est, surr_path)
    sha256 = hashlib.sha256(surr_path.read_bytes()).hexdigest()
    surr_path.with_suffix(".json").write_text(
        json.dumps(
            {
                "train_cells": [8, 9],
                "feature_schema": "qeq_local_phys",
                "feature_dim": 41,
                "prediction_target": "Q_P2D - Q_eq_bounded",
                "weighting": "cell_equal",
                "zero_validation_leakage": True,
                "zero_test_leakage": True,
                "validation_overlap_count": 0,
                "test_overlap_count": 0,
                "surrogate_sha256": sha256,
            }
        ),
        encoding="utf-8",
    )

    out = infer_endpoint_conditional_11d(
        context=ctx,
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=model_dir,
        prior_config=prior_cfg,
        mode="capacity_weighted_medoid",
        draw_count=8,
        seed=0,
        seed_mode="per_endpoint_hash",
        capacity_surrogate_path=surr_path,
        posterior_loader=lambda *a, **k: object(),
        draw_sampler=lambda *a, **k: (valid_draws, {"status": "bounded_rejection_complete"}),
    )
    expected_q_hat = qeq_win["q_eq_bounded_ah"] + est.predict(x41)
    expected_coords, expected_idx, _ = select_capacity_weighted_medoid(
        valid_draws, expected_q_hat, prior_config=prior_cfg
    )
    assert out["draw_index"] == expected_idx
    assert out["sampling_coordinates_11d"] == pytest.approx(expected_coords.tolist())
    assert out["selected_predicted_capacity_ah"] == pytest.approx(float(expected_q_hat[expected_idx]))
    assert out["selector_identity"] == {
        "eleven_d_mode": "capacity_weighted_medoid",
        "feature_schema": "qeq_local_phys",
        "surrogate_sha256": sha256,
        "surrogate_path": str(surr_path.resolve()),
    }


def test_layer2_qeq_fail_closed_on_invalid_physical_inputs():
    from identification_11d.layer2_qeq import (
        _electrode_pre_solve_stats,
        build_layer2_feature_matrix,
        compute_quasi_static_capacity_window,
    )

    valid_row = np.array(
        [[-14.0, -14.0, -5.0, -5.0, 1.0, 1.0, -3.0, 0.65, 0.60, 0.80, 0.20]],
        dtype=np.float64,
    )
    # NaN / Inf in theta
    nan_row = valid_row.copy()
    nan_row[0, 0] = np.nan
    with pytest.raises(ValueError):
        compute_quasi_static_capacity_window(nan_row, 0.95)
    # Non-positive eps_s_n or eps_s_p
    for col in (7, 8):
        bad_eps = valid_row.copy()
        bad_eps[0, col] = 0.0
        with pytest.raises(ValueError):
            compute_quasi_static_capacity_window(bad_eps, 0.95)
        bad_eps[0, col] = -0.1
        with pytest.raises(ValueError):
            compute_quasi_static_capacity_window(bad_eps, 0.95)
    # Invalid accessible_fraction
    for bad_frac in (0.0, -0.2, 1.01, np.nan, np.inf):
        with pytest.raises(ValueError):
            compute_quasi_static_capacity_window(valid_row, bad_frac)
    # Extreme underflowing R_f
    bad_rf = valid_row.copy()
    bad_rf[0, 6] = -1000.0
    with pytest.raises(ValueError):
        compute_quasi_static_capacity_window(bad_rf, 0.95)

    # build_layer2_feature_matrix must fail closed on non-positive l_sei / eps_e / invalid stats
    bad_summary = {
        "accessible_fraction": 0.95,
        "l_sei_m": 0.0,
        "l_sei_ratio_5nm": 0.0,
        "eps_e_n": 0.26,
        "eps_e_p": 0.36,
        "negative": {
            "eps_native_mean": 0.65,
            "eps_native_max": 0.66,
            "c_native_mean": 28000.0,
            "c_native_min": 25000.0,
            "c_native_max": 32000.0,
            "delta_theta_surf_mean": 0.005,
            "c_axial_std": 500.0,
        },
        "positive": {
            "eps_native_mean": 0.56,
            "eps_native_max": 0.57,
            "c_native_mean": 9500.0,
            "c_native_min": 9400.0,
            "c_native_max": 9600.0,
            "delta_theta_surf_mean": -0.001,
            "c_axial_std": 50.0,
        },
    }
    with pytest.raises(ValueError):
        build_layer2_feature_matrix(valid_row, bad_summary, feature_set="qeq_local_phys")

    # _electrode_pre_solve_stats must fail closed on invalid native fields
    with pytest.raises(ValueError):
        _electrode_pre_solve_stats(
            np.array([0.0, 0.5]),
            np.array([[1000.0, 1000.0], [1000.0, 1000.0]]),
            np.array([0.5, 0.5]),
            np.array([0.5, 0.5]),
            c_s_max=30000.0,
        )
    with pytest.raises(ValueError):
        _electrode_pre_solve_stats(
            np.array([0.5, 0.5]),
            np.array([[np.nan, 1000.0], [1000.0, 1000.0]]),
            np.array([0.5, 0.5]),
            np.array([0.5, 0.5]),
            c_s_max=30000.0,
        )


def test_endpoint_pool_shard_prior_sampling_and_frozen_mechanics_flow(monkeypatch, tmp_path):
    from scripts import joule_mj1_endpoint_pool_shard as pool_shard
    from scripts.joule_mj1_cccv_interval import _equation_diagnostic_spec
    from cccv_simulation.cccv_engine import _is_registered_frozen_composite_spec

    assert pool_shard._manifest_uses_frozen_composite_mechanics({}) is False
    assert pool_shard._manifest_uses_frozen_composite_mechanics(
        {"use_frozen_composite_mechanics": True}
    ) is True
    expected = _equation_diagnostic_spec(
        SimpleNamespace(
            enable_stress_lam_telemetry=False,
            extra_reservoir_ul=0.0,
            lam_mode=None,
            lam_beta_n_log10=None,
            volume_stress_mode=None,
        ),
        {"seven_d_log10": []},
    )
    assert pool_shard._frozen_composite_mechanics_spec() == expected
    assert _is_registered_frozen_composite_spec(expected)

    spec_path = tmp_path / "candidate_spec.json"
    seven_d = [-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0]
    spec_path.write_text(
        json.dumps({"theta_log10": seven_d, "candidate_role": "native_checkpoint_preserved"}),
        encoding="utf-8",
    )
    candidate = SimpleNamespace(candidate_id=0, physical_parameters_by_name={})
    boundary = SimpleNamespace(accessible_fraction=0.9)
    checkpoint = SimpleNamespace(
        pending_handoff=object(),
        boundary=boundary,
        mechanical_lam_increment_mol=0.0,
    )
    context = SimpleNamespace(boundary=boundary)
    sim_config = {"interval_pilot": {}}
    monkeypatch.setattr(pool_shard, "load_prior_config", lambda _path: {})
    monkeypatch.setattr(
        pool_shard,
        "_load_json",
        lambda path: sim_config if Path(path).name == "sim.json" else json.loads(spec_path.read_text()),
    )
    monkeypatch.setattr(pool_shard, "data_root", lambda: tmp_path)
    monkeypatch.setattr(pool_shard, "results_root", lambda: tmp_path)
    monkeypatch.setattr(
        pool_shard,
        "generate_mixture_candidates",
        lambda **_kwargs: ((candidate,), {"seed": 1001, "requested_count": 1}),
    )
    monkeypatch.setattr(pool_shard, "_validate_endpoint_checkpoint_metadata", lambda *a, **k: {})
    monkeypatch.setattr(pool_shard, "load_endpoint_checkpoint", lambda _path: checkpoint)
    monkeypatch.setattr(
        pool_shard.NativeEndpointContext,
        "from_rpt_checkpoint",
        staticmethod(lambda _checkpoint: context),
    )
    monkeypatch.setattr(pool_shard, "_validate_endpoint_checkpoint_context", lambda *a, **k: None)
    monkeypatch.setattr(
        pool_shard,
        "EndpointRPTCondition",
        lambda **_kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        pool_shard.np,
        "load",
        lambda *_a, **_k: np.zeros((100, 2), dtype=np.float32),
    )
    hidden = {
        "solver_config": {
            "max_step_duration": "48 hours",
            "var_pts": {"x_n": 2},
            "rtol": 1e-6,
            "atol": 1e-6,
            "registered_algebraic_root_tol": 1e-10,
            "registered_algebraic_root_step_tol": 1e-10,
        },
        "domain": {
            "amount_tolerance_mol": 1e-8,
            "volume_tolerance_m3": 1e-8,
            "ec_partial_molar_volume_m3_mol": 1e-5,
        },
        "reference": {},
        "solver_factory": lambda: object(),
    }
    monkeypatch.setattr(pool_shard, "_hidden_inputs", lambda *a, **k: hidden)
    monkeypatch.setattr(
        pool_shard,
        "_interval_candidate",
        lambda *a, **k: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9}
        ),
    )
    monkeypatch.setattr(
        pool_shard,
        "build_endpoint_fixed_parameter_candidate",
        lambda **_kwargs: SimpleNamespace(parameter_values={}),
    )
    created_forwards = []
    registered_solver = object()
    registered_solver_kwargs = []
    monkeypatch.setattr(
        pool_shard,
        "build_registered_idaklu_solver",
        lambda **kwargs: (registered_solver_kwargs.append(kwargs) or registered_solver),
    )

    class FakeForward:
        def __init__(self, **kwargs):
            self.equation_diagnostic = kwargs["equation_diagnostic"]
            self.parameter_values = kwargs["full_parameter_values"]
            self.solver = kwargs["solver"]
            self.model = SimpleNamespace(equation_diagnostic=self.equation_diagnostic)
            created_forwards.append(self)

    monkeypatch.setattr(pool_shard, "JouleMj1WettedDomainForward", FakeForward)
    runner_forwards = []

    def fake_runner(request, **_kwargs):
        runner_forwards.append(request.forward)
        return {"status": "completed"}

    monkeypatch.setattr(pool_shard, "run_endpoint_rpt200_0p1c_batch", fake_runner)

    def fake_dataset(_condition, candidates, **kwargs):
        forward = kwargs["forward_factory"](candidates[0])
        kwargs["runner"](SimpleNamespace(forward=forward))
        return SimpleNamespace(
            success_count=1,
            attempts=({"candidate_id": 0, "status": "completed"},),
        )

    monkeypatch.setattr(pool_shard, "build_endpoint_sbi_dataset", fake_dataset)
    monkeypatch.setattr(pool_shard, "save_endpoint_sbi_dataset", lambda *_a, **_k: None)
    entry = {
        "slug": "cell_1_rpt_200",
        "cell_id": 1,
        "start_rpt_cycle": 100,
        "target_rpt_cycle": 200,
        "candidate_count": 1,
        "prior_seed": 1001,
        "sampling_mode": "prior",
        "checkpoint_path": str(tmp_path / "checkpoint.json"),
        "source_7d_spec_path": str(spec_path),
        "protocol_history": "DMMHH",
        "protocol_code": "M",
    }
    result = pool_shard.run_endpoint_shard(
        manifest={
            "prior_config_path": "prior.json",
            "simulation_config_path": "sim.json",
            "use_frozen_composite_mechanics": True,
        },
        entry=entry,
        shard_index=0,
        num_shards=1,
        shard_output_dir=tmp_path / "shard",
    )

    assert len(created_forwards) == 1
    assert created_forwards[0].equation_diagnostic == expected
    assert created_forwards[0].solver is registered_solver
    assert registered_solver_kwargs[0] == {
        "rtol": 1e-6,
        "atol": 1e-6,
        "root_tol": 1e-10,
        "root_step_tol": 1e-10,
    }
    assert runner_forwards == created_forwards
    assert result["use_frozen_composite_mechanics"] is True
    done = json.loads((tmp_path / "shard/shard_done.json").read_text(encoding="utf-8"))
    assert done["use_frozen_composite_mechanics"] is True
