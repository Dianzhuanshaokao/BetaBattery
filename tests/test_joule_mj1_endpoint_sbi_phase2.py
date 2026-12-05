"""TDD unit tests for Phase 2 MSCC 11D re-identification extensions."""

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
from identification_11d.sbi_0p1c_prior import domain_diagnostics
from mscc_simulation.dryout_bridge import DryoutBoundary
from mscc_simulation.endpoint_state import NativeEndpointContext
from mscc_simulation.wetted_domain import SolidLithiumInventory
from mscc_simulation.wetted_domain_boundary import AccessibleDomainBoundary
from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

ROOT = Path(__file__).resolve().parents[1]
RPT200_PHASE = "rpt200_full_charge_after_soc_pulses"


def test_phase2_reload_gate_is_strict_and_aggregate_recomputes_old_flags(tmp_path):
    from decimal import Decimal

    from mscc_simulation.capacity_metrics import capacity_error_ah, passes_capacity_tolerance
    from scripts.joule_mj1_phase2_replay_eval import (
        RELOAD_CAPACITY_TOLERANCE_AH,
        _capacity_error_ah,
        _passes_reload_capacity_tolerance,
        aggregate_eval_results,
    )

    assert RELOAD_CAPACITY_TOLERANCE_AH == 0.005
    assert _passes_reload_capacity_tolerance(0.004999999)
    assert not _passes_reload_capacity_tolerance(0.005)
    assert _passes_reload_capacity_tolerance(3.204, 3.200)
    assert not _passes_reload_capacity_tolerance(3.205, 3.200)
    assert _capacity_error_ah(3.205, 3.200) == Decimal("0.005")
    assert capacity_error_ah(3.205, 3.200) == Decimal("0.005")
    assert passes_capacity_tolerance(3.204, 3.200)
    assert not passes_capacity_tolerance(3.205, 3.200)
    assert not _passes_reload_capacity_tolerance("nan")

    manifest = {"endpoints": [{"slug": "a"}, {"slug": "b"}, {"slug": "c"}]}
    out = tmp_path / "replay"
    out.mkdir()
    for slug, err, stale_flag, q_reload, q_obs in (
        ("a", 0.004, False, 3.204, 3.200),
        ("b", 0.005, True, 3.205, 3.200),
        ("c", 0.006, True, 3.206, 3.200),
    ):
        (out / f"{slug}.json").write_text(
            json.dumps(
                {
                    "slug": slug,
                    "status": "completed",
                    "protocol_source": "mscc",
                    "target_rpt_cycle": 200,
                    "abs_capacity_err_ah": err,
                    "pass_5mah": stale_flag,
                    "q_reload_ah": q_reload,
                    "q_obs_ah": q_obs,
                    "voltage_rmse_mv": 1.0,
                }
            ),
            encoding="utf-8",
        )
    summary = aggregate_eval_results(eval_manifest=manifest, output_dir=out)
    assert summary["capacity_acceptance_rule"] == "abs_capacity_err_ah < 0.005"
    assert summary["overall"]["passed_5mah"] == 1

    missing_manifest = {
        "endpoints": [
            {"slug": "a", "protocol_source": "mscc", "target_rpt_cycle": 200},
            {"slug": "b", "protocol_source": "mscc", "target_rpt_cycle": 300},
            {"slug": "c", "protocol_source": "mdh", "target_rpt_cycle": 200},
        ]
    }
    missing_out = tmp_path / "missing_replay"
    missing_out.mkdir()
    (missing_out / "a.json").write_text((out / "a.json").read_text(encoding="utf-8"), encoding="utf-8")
    missing_summary = aggregate_eval_results(eval_manifest=missing_manifest, output_dir=missing_out)
    assert missing_summary["status"] == "incomplete"
    assert missing_summary["overall"]["total"] == 3
    assert missing_summary["overall"]["completed"] == 1
    assert missing_summary["overall"]["passed_5mah"] == 1
    assert missing_summary["by_protocol_source"]["mscc"]["total"] == 2
    assert missing_summary["by_protocol_source"]["mdh"]["total"] == 1
    missing_rows = [row for row in missing_summary["endpoints"] if row["status"] == "missing"]
    assert {row["slug"] for row in missing_rows} == {"b", "c"}
    assert all("q_reload_ah" not in row and "q_obs_ah" not in row for row in missing_rows)

    from scripts.joule_mj1_phase2_replay_eval import (
        REGISTERED_PHASE2_VALIDATION_KEYS,
        _enforce_holdout_replay_gate,
        _validate_holdout_validation_summary,
    )

    model_dir = tmp_path / "official_model"
    model_dir.mkdir()
    split_doc = json.loads((ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8"))
    val_cells = [int(c) for c in split_doc["cell_ids"]["validation"]]
    test_cell = int(split_doc["cell_ids"]["test"][0])

    def _valid_33_rows(m_dir: Path) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for proto, cell_id, rpt in sorted(REGISTERED_PHASE2_VALIDATION_KEYS):
            rows.append(
                {
                    "slug": f"{proto}_cell_{cell_id}_rpt_{rpt}",
                    "cell_id": cell_id,
                    "group": "validation",
                    "protocol_source": proto,
                    "target_rpt_cycle": rpt,
                    "status": "completed",
                    "q_obs_ah": 3.100,
                    "q_reload_ah": 3.101,
                    "abs_capacity_err_ah": 0.001,
                    "pass_5mah": True,
                    "model_dir": str(m_dir),
                }
            )
        return rows

    validation_summary_path = tmp_path / "validation_summary.json"
    validation_summary_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "missing_endpoints": [],
                "capacity_acceptance_rule": "abs_capacity_err_ah < 0.005",
                "overall": {"total": 33, "completed": 33, "passed_5mah": 33},
                "endpoints": _valid_33_rows(model_dir),
            }
        ),
        encoding="utf-8",
    )
    assert _validate_holdout_validation_summary(validation_summary_path, model_dir=model_dir)["status"] == "complete"

    # Replacing a registered validation key (mdh, 12, 200) -> (mdh, 12, 900) must be rejected.
    wrong_key_rows = _valid_33_rows(model_dir)
    for row in wrong_key_rows:
        if (row["protocol_source"], row["cell_id"], row["target_rpt_cycle"]) == ("mdh", 12, 200):
            row["target_rpt_cycle"] = 900
            row["slug"] = "mdh_cell_12_rpt_900"
            break
    wrong_key_path = tmp_path / "wrong_key_summary.json"
    wrong_key_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "missing_endpoints": [],
                "capacity_acceptance_rule": "abs_capacity_err_ah < 0.005",
                "overall": {"total": 33, "completed": 33, "passed_5mah": 33},
                "endpoints": wrong_key_rows,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="differs from registered 33-endpoint"):
        _validate_holdout_validation_summary(wrong_key_path, model_dir=model_dir)

    # Stub rows with only model_dir (missing keys/residuals) must be rejected.
    stub_summary_path = tmp_path / "stub_summary.json"
    stub_summary_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "missing_endpoints": [],
                "capacity_acceptance_rule": "abs_capacity_err_ah < 0.005",
                "overall": {"total": 33, "completed": 33, "passed_5mah": 33},
                "endpoints": [{"model_dir": str(model_dir)} for _ in range(33)],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete|lacks"):
        _validate_holdout_validation_summary(stub_summary_path, model_dir=model_dir)

    # Row failing <5 mAh must be rejected even if overall claims 33/33.
    failing_rows = _valid_33_rows(model_dir)
    failing_rows[0]["q_reload_ah"] = 3.106
    failing_rows[0]["abs_capacity_err_ah"] = 0.006
    failing_summary_path = tmp_path / "failing_summary.json"
    failing_summary_path.write_text(
        json.dumps(
            {
                "status": "complete",
                "missing_endpoints": [],
                "capacity_acceptance_rule": "abs_capacity_err_ah < 0.005",
                "overall": {"total": 33, "completed": 33, "passed_5mah": 33},
                "endpoints": failing_rows,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="<5 mAh"):
        _validate_holdout_validation_summary(failing_summary_path, model_dir=model_dir)

    # Mislabeled or unlabeled registered test cells cannot bypass the test gate.
    with pytest.raises(ValueError, match="mislabeled test cell"):
        _enforce_holdout_replay_gate(
            [{"slug": f"mscc_cell_{test_cell}_rpt_200", "cell_id": test_cell, "group": "validation"}],
            validation_summary_path=None,
            model_dir=model_dir,
        )
    with pytest.raises(ValueError, match="requires --validation-summary"):
        _enforce_holdout_replay_gate(
            [{"slug": f"mscc_cell_{test_cell}_rpt_200", "cell_id": test_cell}],
            validation_summary_path=None,
            model_dir=model_dir,
        )
    assert (
        _enforce_holdout_replay_gate(
            [{"slug": f"mscc_cell_{val_cells[0]}_rpt_200", "cell_id": val_cells[0], "group": "validation"}],
            validation_summary_path=None,
            model_dir=model_dir,
        )
        is None
    )

    validation_summary_path.write_text(
        validation_summary_path.read_text(encoding="utf-8").replace("official_model", "other_model"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="estimator paths"):
        _validate_holdout_validation_summary(validation_summary_path, model_dir=model_dir)


def test_targeted_phase2_configs_change_one_factor_from_model_i(tmp_path):
    from scripts.joule_mj1_phase2_build_configs import (
        build_targeted_variant_configs,
        write_targeted_variant_configs,
    )

    base = json.loads(
        (results_root() / "MSCC/joule_mj1_phase2_ablation/configs/model_i_r1r2_pcv16_vdrop05.json")
        .read_text(encoding="utf-8")
    )
    variants = build_targeted_variant_configs(base)
    assert tuple(variants) == ("importance_weighted", "r2_only", "v_dropout_015")
    assert variants["importance_weighted"]["training"]["loss_mode"] == "importance_weighted"
    assert base["training"]["loss_mode"] == "proposal_cv"
    assert variants["v_dropout_015"]["flow"]["embedding"]["v_dropout"] == 0.15
    assert base["flow"]["embedding"]["v_dropout"] == 0.05

    r2 = variants["r2_only"]
    assert all("extra_pools" not in entry for entry in r2["cell_endpoints"])
    assert all("phase2_r2_pools" in entry["pool_dir"] for entry in r2["cell_endpoints"])
    assert r2["training"] == base["training"]
    for name, cfg in variants.items():
        assert cfg["model_artifact_root"] != base["model_artifact_root"]
        assert cfg["results_root"] != base["results_root"]
        assert cfg["cell_groups"] == base["cell_groups"]

    output_dir = tmp_path / "targeted"
    paths = write_targeted_variant_configs(
        base_config_path=results_root() / "MSCC/joule_mj1_phase2_ablation/configs/model_i_r1r2_pcv16_vdrop05.json",
        output_dir=output_dir,
    )
    assert tuple(paths) == ("importance_weighted", "r2_only", "v_dropout_015")
    assert len(list(output_dir.glob("model_targeted_*.json"))) == 3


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
    from identification_11d.sbi_0p1c_posterior import build_prior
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
    from identification_11d.sbi_0p1c_prior import sample_prior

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
    from identification_11d.sbi_0p1c_posterior import build_prior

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
    from identification_11d.sbi_0p1c_prior import sample_prior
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
            shard_dir = tmp_path / "shards" / "mscc_c1_200" / f"shard_{s_idx}"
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
        "slug": "mscc_c1_200",
        "pool_subdir": "mscc_c1_200",
        "cell_id": 1,
        "start_rpt_cycle": 100,
        "target_rpt_cycle": 200,
        "candidate_count": 12,
        "prior_seed": 7001,
        "protocol_source": "mscc",
        "protocol_code": "MSCC",
        "protocol_history": "D",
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
    pool_dir = tmp_path / "pools" / "mscc_c1_200"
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
    from identification_11d.sbi_0p1c_posterior import build_estimator, build_prior
    from identification_11d.sbi_0p1c_prior import domain_diagnostics, validate_prior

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
    from identification_11d.sbi_0p1c_prior import validate_prior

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

    from mscc_simulation.arbitrary_rpt_runner import _effective_eleven_d_seed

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
    from identification_11d.sbi_0p1c_prior import sample_prior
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
    from identification_11d.sbi_0p1c_prior import sample_prior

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


def test_development_cv_partitions_whole_cells_and_preserves_n8():
    from scripts import joule_mj1_phase2_dev_cv as cv

    template = cv.read(cv.root().parent / "configs" / cv.TEMPLATE)
    rows = cv.dev_entries(template)
    folds = cv.make_folds(rows)
    assert cv.make_folds(list(reversed(rows))) == folds
    assert sorted(c for fold in folds for c in fold["outer"]) == sorted(cv.DEV)
    counts, mdh_counts = [], []
    for k, fold in enumerate(folds):
        tr, es, ev = map(set, (fold["train"], fold["stopping"], fold["outer"]))
        assert (len(tr), len(es), len(ev)) == (14, 4, 6)
        assert not (tr & es or tr & ev or es & ev)
        outer = [e for e in rows if e["cell_id"] in ev]
        counts.append(len(outer))
        mdh_counts.append(len({e["cell_id"] for e in outer if e["protocol_source"] == "mdh"}))
        for rank in cv.RANKS:
            cfg = cv.config_for(template, rows, fold, rank, k)
            assert cfg["cell_groups"] == dict(
                train=sorted(tr), validation=sorted(es), test=[], group_key="cell_id"
            )
            assert {e["cell_id"] for e in cfg["cell_endpoints"]} == tr | es == cv.DEV - ev
            for entry in cfg["cell_endpoints"]:
                assert entry["group"] == ("train" if entry["cell_id"] in tr else "validation")
                assert all(
                    Path(entry[key]).is_absolute()
                    for key in (
                        "pool_dir",
                        "checkpoint_path",
                        "source_7d_spec_path",
                        "observation_qv_path",
                        "observation_report_path",
                    )
                )
                assert all(Path(p["pool_dir"]).is_absolute() for p in entry["extra_pools"])
            assert cfg["cv_internal_early_stopping_only"]
            assert cfg["flow"] == template["flow"] and cfg["training"] == template["training"]
            assert cfg["condition_projection"] == dict(template["condition_projection"], rank=rank)
    assert sorted(counts) == [22, 22, 23, 23]
    assert sorted(mdh_counts) == [1, 1, 2, 2]


def test_development_selectors_match_candidate_distances_and_reject_invalid_tail():
    from identification_11d.endpoint_evaluation import (
        select_capacity_weighted_medoid,
        select_density_top_half_medoid,
        select_in_domain_medoid,
    )
    from identification_11d.sbi_0p1c_prior import sample_prior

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


def test_capacity_surrogate_uses_only_outer_train_synthetic_rows(tmp_path):
    from scripts import joule_mj1_phase2_dev_cv as cv

    cells = sorted(cv.DEV)
    fold = dict(outer=cells[:6], train=cells[6:20], stopping=cells[20:])
    data = []
    for cell in cells[6:]:
        pools = []
        for stage in range(2):
            path = tmp_path / f"cell_{cell}_pool_{stage}"
            path.mkdir()
            (path / "native_condition.json").write_text(
                json.dumps(dict(cell_id=cell, rpt_cycle=200, accessible_fraction=0.9))
            )
            np.savez(
                path / "completed_samples.npz",
                theta=np.ones((2, 11)),
                observations=np.full((2, 100, 2), cell + stage, dtype="float32"),
            )
            pools.append(dict(pool_dir=str(path)))
        data.append(dict(cell_id=cell, target_rpt_cycle=200, **pools[0], extra_pools=pools[1:]))
    cfg = dict(cell_endpoints=data)
    x, y, group = cv.synthetic_training_rows(cfg, fold)
    assert set(group) == set(cells[6:]) and len(x) == 72
    for cell in cells[6:]:
        np.testing.assert_array_equal(
            y[group == cell], 3.5 * np.array([cell, cell, cell + 1, cell + 1])
        )
    cfg["cell_endpoints"].append(dict(cell_id=cells[0], pool_dir="forbidden"))
    with pytest.raises(ValueError, match="roster"):
        cv.synthetic_training_rows(cfg, fold)


def test_development_cv_shares_pool_and_resumes_only_missing_reloads(tmp_path, monkeypatch):
    from scripts import joule_mj1_phase2_dev_cv as cv

    template = cv.read(cv.root().parent / "configs" / cv.TEMPLATE)
    rows = cv.dev_entries(template)
    folds = cv.make_folds(rows)
    cell = rows[0]["cell_id"]
    (k,) = [i for i, fold in enumerate(folds) if cell in fold["outer"]]
    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    cv.publish(tmp_path / "manifest.json", dict(folds=folds, endpoints=rows))
    cfg = cv.config_for(template, rows, folds[k], 10, k)
    cv.publish(tmp_path / "configs" / f"fold_{k}_svd10.json", cfg)
    pools, solves = [], []

    def draw_pool(entry, config, fold, rank):
        pools.append((entry["cell_id"], fold, rank))
        return {"selected": dict(zip(cv.SELECTORS, [9, 12, 9]))}

    def solve(entry, pool, idx, directory):
        solves.append(idx)
        if len(solves) == 2:
            raise OSError("interrupted")
        return {"particle_index": idx}

    monkeypatch.setattr(cv, "make_pool", draw_pool)
    monkeypatch.setattr(cv, "reload_particle", solve)
    with pytest.raises(OSError, match="interrupted"):
        cv.eval_endpoint(0, 10)
    cv.eval_endpoint(0, 10)
    cv.eval_endpoint(0, 10)
    assert pools == [(cell, k, 10)]
    assert solves == [9, 12, 12]


def test_paired_cv_aggregate_counts_shared_failures_in_every_denominator(tmp_path, monkeypatch):
    from scripts import joule_mj1_phase2_dev_cv as cv

    rows = cv.dev_entries(cv.read(cv.root().parent / "configs" / cv.TEMPLATE))
    folds = cv.make_folds(rows)
    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    cv.publish(tmp_path / "manifest.json", dict(folds=folds, endpoints=rows))
    for k, fold in enumerate(folds):
        cv.publish(
            tmp_path / "surrogates" / f"fold_{k}.json",
            {"train_cells": fold["train"] + fold["stopping"]},
        )
        for entry in (e for e in rows if e["cell_id"] in fold["outer"]):
            for rank in cv.RANKS:
                directory = tmp_path / "reloads" / f"fold_{k}_svd{rank}" / entry["slug"]
                pool = dict(
                    fold=k,
                    rank=rank,
                    cell_id=entry["cell_id"],
                    rpt=entry["target_rpt_cycle"],
                    selected=dict(zip(cv.SELECTORS, (0, 0, 1))),
                    draws=[[0] * 11, [1] * 11],
                    off_subspace_l2=2.0,
                    model_dir=str(tmp_path / f"fold_{k}_svd{rank}"),
                )
                cv.publish(directory / "pool.json", pool)
                for idx in (0, 1):
                    failed = entry["cell_id"] == 1 and idx == 0
                    cv.publish(
                        directory / f"particle_{idx}.json",
                        dict(
                            status="execution_failed" if failed else "completed",
                            abs_capacity_err_ah=None if failed else 0.004,
                            pass_5mah=not failed,
                            particle_index=idx,
                            coordinates=pool["draws"][idx],
                            model_dir=pool["model_dir"],
                        ),
                    )
    cv.aggregate()
    report = cv.read(tmp_path / "c2_dev_4fold_cv_summary.json")
    assert report["unique_reloads"] == 360
    assert len(report["rows"]) == 540
    assert report["development_recommendation"] == [10, "capacity_weighted_medoid"]
    for row in report["table"]:
        assert row["overall"]["n"] == 90 and row["by_rpt"]["300"]["n"] == 24
        assert row["overall"]["crashes"] == (0 if row["selector"] == cv.SELECTORS[2] else 4)
        assert row["overall"]["mae_mah"] == 4


def test_fit_dev24_surrogate_rejects_val_test_leakage_and_matches_c2_schema(tmp_path, monkeypatch):
    import joblib
    from scripts import joule_mj1_phase2_dev_cv as cv

    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    (tmp_path.parent / "configs").mkdir(parents=True, exist_ok=True)
    fake_entries = []
    for cell in sorted(cv.DEV):
        pool_dir = tmp_path / "pools" / f"cell_{cell}"
        pool_dir.mkdir(parents=True, exist_ok=True)
        (pool_dir / "native_condition.json").write_text(
            json.dumps({"cell_id": cell, "rpt_cycle": 200, "accessible_fraction": 0.95}),
            encoding="utf-8",
        )
        rng = np.random.default_rng(cell)
        theta = rng.uniform(0.1, 0.8, size=(6, 11))
        obs = np.full((6, 100, 2), 0.9, dtype=np.float32)
        np.savez(pool_dir / "completed_samples.npz", theta=theta, observations=obs)
        fake_entries.append(
            {
                "cell_id": cell,
                "target_rpt_cycle": 200,
                "group": "train",
                "pool_dir": str(pool_dir),
                "extra_pools": [],
            }
        )
    (tmp_path.parent / "configs" / cv.TEMPLATE).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cv, "dev_entries", lambda _tpl: fake_entries)

    cv.fit_dev24_surrogate()
    meta = cv.read(tmp_path / "surrogates" / "dev24_full.json")
    assert meta["cell_count"] == 24
    assert meta["train_cells"] == sorted(cv.DEV)
    assert meta["feature_dim"] == 14
    assert meta["zero_validation_leakage"] is True
    assert meta["zero_test_leakage"] is True
    assert meta["validation_overlap_count"] == 0
    assert meta["test_overlap_count"] == 0
    model = joblib.load(tmp_path / "surrogates" / "dev24_full.joblib")
    preds = model.predict(cv.capacity_features(np.ones((3, 11)), 0.95))
    assert preds.shape == (3,)

    # Injecting a validation cell (cell 5) must fail closed.
    leaked_entries = list(fake_entries)
    leaked_entries[0] = {**fake_entries[0], "cell_id": 5}
    monkeypatch.setattr(cv, "dev_entries", lambda _tpl: leaked_entries)
    with pytest.raises(ValueError, match="DEV=24"):
        cv.fit_dev24_surrogate()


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
    from identification_11d.sbi_0p1c_prior import sample_prior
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


def test_layer2_eval_missing_never_overwrites_cached_and_aggregate_checks_gate(tmp_path, monkeypatch):
    from scripts import joule_mj1_phase2_dev_cv as cv

    rows = cv.dev_entries(cv.read(cv.root().parent / "configs" / cv.TEMPLATE))
    fake_data_root = tmp_path / "data"
    fake_results_root = tmp_path / "results_obs"
    monkeypatch.setattr(cv, "data_root", lambda: fake_data_root)
    monkeypatch.setattr(cv, "results_root", lambda: fake_results_root)
    canonical_rows = []
    auth_q_obs = None
    for row in rows:
        obs_npy = cv._registered_observation_qv_path(row)
        obs_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(obs_npy, np.full((100, 2), 3.100 / 3.5, dtype=np.float32))
        if auth_q_obs is None:
            auth_q_obs = float(np.asarray(np.load(obs_npy), dtype=np.float64)[-1, 0] * 3.5)
        canonical_rows.append({**row, "observation_qv_path": str(obs_npy)})
    rows = canonical_rows
    folds = cv.make_folds(rows)
    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    cv.publish(tmp_path / "manifest.json", dict(folds=folds, endpoints=rows))
    cv.publish(
        tmp_path / "c2_dev_4fold_cv_summary.json",
        {
            "table": [
                {
                    "rank": 10,
                    "selector": "capacity_weighted_medoid",
                    "overall": {"n": 90, "passes": 52, "crashes": 0, "mae_mah": 5.372},
                }
            ]
        },
    )

    selections = []
    missing_backfills = []
    for idx, entry in enumerate(rows):
        (k,) = [i for i, f in enumerate(folds) if entry["cell_id"] in f["outer"]]
        d = tmp_path / "reloads" / f"fold_{k}_svd10" / entry["slug"]
        pool = dict(
            fold=k,
            rank=10,
            cell_id=entry["cell_id"],
            rpt=entry["target_rpt_cycle"],
            draws=[[0.0] * 11, [1.0] * 11],
            off_subspace_l2=2.0,
            model_dir=str(tmp_path / f"fold_{k}_svd10"),
        )
        cv.publish(d / "pool.json", pool)
        sel_idx = 0 if idx > 0 else 1
        p_path = d / f"particle_{sel_idx}.json"
        if idx > 0:
            cv.publish(
                p_path,
                {
                    "status": "completed",
                    "cell_id": entry["cell_id"],
                    "target_rpt_cycle": entry["target_rpt_cycle"],
                    "q_obs_ah": auth_q_obs,
                    "q_reload_ah": auth_q_obs + (0.002 if idx < 55 else 0.010),
                    "abs_capacity_err_ah": 0.002 if idx < 55 else 0.010,
                    "particle_index": sel_idx,
                    "coordinates": pool["draws"][sel_idx],
                    "model_dir": pool["model_dir"],
                },
            )
        else:
            missing_backfills.append(
                {
                    "task_index": 0,
                    "endpoint_index": 0,
                    "fold": k,
                    "slug": entry["slug"],
                    "particle_index": sel_idx,
                    "particle_path": str(p_path),
                }
            )
        selections.append(
            {
                "index": idx,
                "fold": k,
                "cell_id": entry["cell_id"],
                "rpt": entry["target_rpt_cycle"],
                "slug": entry["slug"],
                "winning_feature_set": "qeq_local_phys",
                "winning_weighting": "cell_equal",
                "selected_particle_index": sel_idx,
                "selected_predicted_capacity_ah": 3.101,
                "selected_q_eq_bounded_ah": 3.120,
                "selected_q_eq_raw_ah": 3.120,
                "selected_both_roots_feasible": True,
                "cached_on_disk": idx > 0,
            }
        )

    cv.publish(
        cv.layer2_root() / "ablation_and_selection.json",
        {
            "cached_selection_count": 89,
            "missing_backfill_count": 1,
            "missing_backfills": missing_backfills,
            "selections": selections,
            "ablation_table": [],
            "fold_winners": [],
            "synthetic_qeq_feasibility": {},
            "outer_pool_qeq_feasibility": {},
        },
    )

    calls = []

    def fake_reload(entry, pool, pidx, directory):
        calls.append((entry["slug"], pidx))
        return {
            "status": "completed",
            "cell_id": entry["cell_id"],
            "target_rpt_cycle": entry["target_rpt_cycle"],
            "q_obs_ah": auth_q_obs,
            "q_reload_ah": auth_q_obs + 0.001,
            "abs_capacity_err_ah": 0.001,
            "particle_index": pidx,
            "coordinates": pool["draws"][pidx],
            "model_dir": pool["model_dir"],
        }

    monkeypatch.setattr(cv, "reload_particle", fake_reload)
    cv.layer2_eval_missing(0)
    assert len(calls) == 1
    # Re-running when cached must NOT call reload_particle or overwrite
    cv.layer2_eval_missing(0)
    assert len(calls) == 1

    cv.layer2_aggregate()
    summary = cv.read(cv.layer2_root() / "layer2_qeq_dev_4fold_cv_summary.json")
    assert summary["overall"]["n"] == 90
    assert summary["overall"]["passes"] == 55
    assert summary["overall"]["crashes"] == 0
    assert summary["lead_a_promotion_gate"]["passes_met"] is True
    assert summary["lead_a_promotion_gate"]["promoted"] is True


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
    from identification_11d.sbi_0p1c_prior import sample_prior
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
    from identification_11d.sbi_0p1c_prior import sample_prior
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


def test_fit_dev24_layer2_surrogate_locks_41d_cell_equal_and_sha256(tmp_path, monkeypatch):
    import hashlib
    from identification_11d.endpoint_shared import load_validated_capacity_surrogate
    from scripts import joule_mj1_phase2_dev_cv as cv

    real_rows = cv.dev_entries(cv.read(cv.root().parent / "configs" / cv.TEMPLATE))
    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    (tmp_path.parent / "configs").mkdir(parents=True, exist_ok=True)
    (tmp_path.parent / "configs" / cv.TEMPLATE).write_text("{}", encoding="utf-8")
    fake_entries = []
    for idx, orig in enumerate(real_rows):
        cell = int(orig["cell_id"])
        rpt = int(orig["target_rpt_cycle"])
        pool_dir = tmp_path / "pools" / f"cell_{cell}_rpt_{rpt}"
        pool_dir.mkdir(parents=True, exist_ok=True)
        (pool_dir / "native_condition.json").write_text(
            json.dumps({"cell_id": cell, "rpt_cycle": rpt, "accessible_fraction": 0.95}),
            encoding="utf-8",
        )
        rng = np.random.default_rng(1000 + idx)
        theta = np.column_stack(
            [
                rng.uniform(-15, -11, 4),
                rng.uniform(-15, -11, 4),
                rng.uniform(-7, -3, 4),
                rng.uniform(-7, -3, 4),
                rng.uniform(0.5, 4.0, 4),
                rng.uniform(0.5, 2.0, 4),
                rng.uniform(-4.5, -1.5, 4),
                rng.uniform(0.45, 0.70, 4),
                rng.uniform(0.42, 0.60, 4),
                rng.uniform(0.50, 0.85, 4),
                rng.uniform(0.05, 0.35, 4),
            ]
        )
        obs = np.full((4, 100, 2), 0.9, dtype=np.float32)
        np.savez(pool_dir / "completed_samples.npz", theta=theta, observations=obs)
        fake_entries.append(
            {
                "cell_id": cell,
                "target_rpt_cycle": rpt,
                "group": "train",
                "slug": orig["slug"],
                "checkpoint_path": str(tmp_path / f"ckpt_{cell}_{rpt}.json"),
                "pool_dir": str(pool_dir),
                "extra_pools": [],
            }
        )
    monkeypatch.setattr(cv, "dev_entries", lambda _tpl: fake_entries)

    def _fake_summary(ckpt_path):
        parts = Path(ckpt_path).stem.split("_")
        cid, rpt = int(parts[1]), int(parts[2])
        return {
            "cell_id": cid,
            "rpt_cycle": rpt,
            "accessible_fraction": 0.95,
            "sei_reference_thickness_m": 5e-9,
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

    import identification_11d.layer2_qeq as l2_mod
    monkeypatch.setattr(l2_mod, "extract_checkpoint_local_summary", _fake_summary)

    cv.fit_dev24_layer2_surrogate()
    surr_dir = tmp_path / "surrogates"
    joblib_path = surr_dir / "dev24_layer2_qeq_local_phys_cell_equal.joblib"
    json_path = surr_dir / "dev24_layer2_qeq_local_phys_cell_equal.json"
    assert joblib_path.is_file() and json_path.is_file()
    meta = cv.read(json_path)
    assert meta["train_cells"] == sorted(cv.DEV)
    assert meta["feature_dim"] == 41
    assert meta["feature_schema"] == "qeq_local_phys"
    assert meta["weighting"] == "cell_equal"
    assert meta["zero_validation_leakage"] is True
    assert meta["zero_test_leakage"] is True
    assert meta["validation_overlap_count"] == 0
    assert meta["test_overlap_count"] == 0
    assert meta["surrogate_sha256"] == hashlib.sha256(joblib_path.read_bytes()).hexdigest()
    loaded = load_validated_capacity_surrogate(joblib_path)
    assert loaded["feature_schema"] == "qeq_local_phys"
    assert loaded["surrogate_sha256"] == meta["surrogate_sha256"]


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


def test_layer2_eval_one_and_aggregate_adversarial_identity_and_qobs_checks(tmp_path, monkeypatch):
    from scripts import joule_mj1_phase2_dev_cv as cv

    rows = cv.dev_entries(cv.read(cv.root().parent / "configs" / cv.TEMPLATE))
    fake_data_root = tmp_path / "data"
    fake_results_root = tmp_path / "results_obs"
    monkeypatch.setattr(cv, "data_root", lambda: fake_data_root)
    monkeypatch.setattr(cv, "results_root", lambda: fake_results_root)
    canonical_rows = []
    auth_q_obs = None
    for row in rows:
        obs_npy = cv._registered_observation_qv_path(row)
        obs_npy.parent.mkdir(parents=True, exist_ok=True)
        np.save(obs_npy, np.full((100, 2), 3.100 / 3.5, dtype=np.float32))
        if auth_q_obs is None:
            auth_q_obs = float(np.asarray(np.load(obs_npy), dtype=np.float64)[-1, 0] * 3.5)
        canonical_rows.append({**row, "observation_qv_path": str(obs_npy)})
    rows = canonical_rows
    folds = cv.make_folds(rows)
    monkeypatch.setattr(cv, "root", lambda: tmp_path)
    cv.publish(tmp_path / "manifest.json", dict(folds=folds, endpoints=rows))
    cv.publish(
        tmp_path / "c2_dev_4fold_cv_summary.json",
        {
            "table": [
                {
                    "rank": 10,
                    "selector": "capacity_weighted_medoid",
                    "overall": {"n": 90, "passes": 52, "crashes": 0, "mae_mah": 5.372},
                }
            ]
        },
    )

    selections = []
    for idx, entry in enumerate(rows):
        (k,) = [i for i, f in enumerate(folds) if entry["cell_id"] in f["outer"]]
        d = tmp_path / "reloads" / f"fold_{k}_svd10" / entry["slug"]
        pool = dict(
            fold=k,
            rank=10,
            cell_id=entry["cell_id"],
            rpt=entry["target_rpt_cycle"],
            draws=[[0.0] * 11, [1.0] * 11],
            off_subspace_l2=2.0,
            model_dir=str(tmp_path / f"fold_{k}_svd10"),
        )
        cv.publish(d / "pool.json", pool)
        p_path = d / "particle_0.json"
        if idx > 0:
            cv.publish(
                p_path,
                {
                    "status": "completed",
                    "cell_id": entry["cell_id"],
                    "target_rpt_cycle": entry["target_rpt_cycle"],
                    "q_obs_ah": auth_q_obs,
                    "q_reload_ah": auth_q_obs + 0.002,
                    "abs_capacity_err_ah": 0.002,
                    "particle_index": 0,
                    "coordinates": pool["draws"][0],
                    "model_dir": pool["model_dir"],
                },
            )
        selections.append(
            {
                "index": idx,
                "fold": k,
                "cell_id": entry["cell_id"],
                "rpt": entry["target_rpt_cycle"],
                "slug": entry["slug"],
                "winning_feature_set": "qeq_local_phys",
                "winning_weighting": "cell_equal",
                "selected_particle_index": 0,
                "selected_predicted_capacity_ah": 3.101,
                "selected_q_eq_bounded_ah": 3.120,
                "selected_q_eq_raw_ah": 3.120,
                "selected_both_roots_feasible": True,
                "cached_on_disk": idx > 0,
            }
        )

    ablation_doc = {
        "cached_selection_count": 89,
        "missing_backfill_count": 1,
        "missing_backfills": [
            {
                "task_index": 0,
                "endpoint_index": 0,
                "fold": selections[0]["fold"],
                "slug": rows[0]["slug"],
                "particle_index": 0,
                "particle_path": str(
                    tmp_path / "reloads" / f"fold_{selections[0]['fold']}_svd10" / rows[0]["slug"] / "particle_0.json"
                ),
            }
        ],
        "selections": selections,
        "ablation_table": [],
        "fold_winners": [],
        "synthetic_qeq_feasibility": {},
        "outer_pool_qeq_feasibility": {},
    }
    cv.publish(cv.layer2_root() / "ablation_and_selection.json", ablation_doc)

    runner_calls = []
    monkeypatch.setattr(cv, "reload_particle", lambda *a: runner_calls.append(a) or {})

    # Forged manifest injecting a validation cell (cell 5) must be rejected before runner.
    forged_manifest = cv.read(tmp_path / "manifest.json")
    forged_manifest["endpoints"][0]["cell_id"] = 5
    forged_manifest["folds"][selections[0]["fold"]]["outer"].append(5)
    (tmp_path / "manifest.json").write_text(json.dumps(forged_manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        cv.layer2_eval_one(0)
    assert runner_calls == []

    # Restore valid manifest, then test mismatched particle_index and fold.
    cv.publish(tmp_path / "manifest.json", dict(folds=folds, endpoints=rows)) if False else (tmp_path / "manifest.json").write_text(
        json.dumps(dict(folds=folds, endpoints=rows)), encoding="utf-8"
    )
    bad_ablation = json.loads(json.dumps(ablation_doc))
    bad_ablation["missing_backfills"][0]["particle_index"] = 1
    (cv.layer2_root() / "ablation_and_selection.json").write_text(json.dumps(bad_ablation), encoding="utf-8")
    with pytest.raises(ValueError):
        cv.layer2_eval_one(0)
    assert runner_calls == []

    bad_ablation = json.loads(json.dumps(ablation_doc))
    bad_ablation["missing_backfills"][0]["fold"] = (selections[0]["fold"] + 1) % 4
    (cv.layer2_root() / "ablation_and_selection.json").write_text(json.dumps(bad_ablation), encoding="utf-8")
    with pytest.raises(ValueError):
        cv.layer2_eval_one(0)
    assert runner_calls == []

    # Restore ablation and populate valid particle_0.json for entry 0
    (cv.layer2_root() / "ablation_and_selection.json").write_text(json.dumps(ablation_doc), encoding="utf-8")
    k0 = selections[0]["fold"]
    p0_path = tmp_path / "reloads" / f"fold_{k0}_svd10" / rows[0]["slug"] / "particle_0.json"
    valid_p0 = {
        "status": "completed",
        "cell_id": rows[0]["cell_id"],
        "target_rpt_cycle": rows[0]["target_rpt_cycle"],
        "q_obs_ah": auth_q_obs,
        "q_reload_ah": auth_q_obs + 0.002,
        "abs_capacity_err_ah": 0.002,
        "particle_index": 0,
        "coordinates": [0.0] * 11,
        "model_dir": str(tmp_path / f"fold_{k0}_svd10"),
    }
    for field, bad_val in [
        ("cell_id", 999),
        ("abs_capacity_err_ah", -1.0),
        ("abs_capacity_err_ah", 0.001),
        ("q_obs_ah", 3.200),
    ]:
        tampered = {**valid_p0, field: bad_val}
        p0_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError):
            cv.layer2_aggregate()

    # Probe C: swapping manifest observation_qv_path to a temp Q-V and syncing replay values must fail!
    p0_path.write_text(json.dumps(valid_p0), encoding="utf-8")
    rogue_obs = tmp_path / "rogue_obs.npy"
    np.save(rogue_obs, np.full((100, 2), 2.900 / 3.5, dtype=np.float32))
    rogue_q = float(np.asarray(np.load(rogue_obs), dtype=np.float64)[-1, 0] * 3.5)
    rogue_manifest = cv.read(tmp_path / "manifest.json")
    rogue_manifest["endpoints"][0]["observation_qv_path"] = str(rogue_obs)
    (tmp_path / "manifest.json").write_text(json.dumps(rogue_manifest), encoding="utf-8")
    p0_path.write_text(
        json.dumps(
            {
                **valid_p0,
                "q_obs_ah": rogue_q,
                "q_reload_ah": rogue_q + 0.001,
                "abs_capacity_err_ah": 0.001,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="registered observation"):
        cv.layer2_aggregate()

    # Restore valid manifest & particle_0, then Probe D: negative particle_index (-1) must be rejected!
    (tmp_path / "manifest.json").write_text(json.dumps(dict(folds=folds, endpoints=rows)), encoding="utf-8")
    p0_path.write_text(json.dumps(valid_p0), encoding="utf-8")
    neg_ablation = json.loads(json.dumps(ablation_doc))
    neg_ablation["selections"][0]["selected_particle_index"] = -1
    (cv.layer2_root() / "ablation_and_selection.json").write_text(json.dumps(neg_ablation), encoding="utf-8")
    neg_p = tmp_path / "reloads" / f"fold_{k0}_svd10" / rows[0]["slug"] / "particle_-1.json"
    neg_p.write_text(
        json.dumps({**valid_p0, "particle_index": -1, "coordinates": [1.0] * 11}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of valid range"):
        cv.layer2_aggregate()

    # Probe E: swapping protocol_source + observation_qv_path on same (cell, RPT) key must fail!
    (cv.layer2_root() / "ablation_and_selection.json").write_text(json.dumps(ablation_doc), encoding="utf-8")
    swapped_manifest = cv.read(tmp_path / "manifest.json")
    orig_entry = swapped_manifest["endpoints"][0]
    alt_source = "mdh" if orig_entry["protocol_source"] == "mscc" else "mscc"
    alt_obs = cv._registered_observation_qv_path(
        {
            **orig_entry,
            "protocol_source": alt_source,
            "slug": f"{alt_source}_cell_{orig_entry['cell_id']}_rpt_{orig_entry['target_rpt_cycle']}",
        }
    )
    alt_obs.parent.mkdir(parents=True, exist_ok=True)
    np.save(alt_obs, np.full((100, 2), 2.850 / 3.5, dtype=np.float32))
    alt_q = float(np.asarray(np.load(alt_obs), dtype=np.float64)[-1, 0] * 3.5)
    swapped_manifest["endpoints"][0]["protocol_source"] = alt_source
    swapped_manifest["endpoints"][0]["observation_qv_path"] = str(alt_obs)
    (tmp_path / "manifest.json").write_text(json.dumps(swapped_manifest), encoding="utf-8")
    p0_path.write_text(
        json.dumps(
            {
                **valid_p0,
                "q_obs_ah": alt_q,
                "q_reload_ah": alt_q + 0.001,
                "abs_capacity_err_ah": 0.001,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="protocol_source"):
        cv.layer2_aggregate()


def test_endpoint_pool_shard_prior_sampling_and_frozen_mechanics_flow(monkeypatch, tmp_path):
    from scripts import joule_mj1_endpoint_pool_shard as pool_shard
    from scripts.joule_mj1_cccv_interval import _equation_diagnostic_spec
    from mscc_simulation.cccv_engine import _is_registered_frozen_composite_spec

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
