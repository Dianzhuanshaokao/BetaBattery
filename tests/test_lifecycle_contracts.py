from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from transition_model.data_factory import SingleChargeOutcome, TransitionDatasetFactory
from transition_model.transition_audit import audit_transition_arrays
from lifecycle.contracts import (
    LIFECYCLE_STATE_KEYS,
    P2D_STATE_KEYS,
    PRIVILEGED_OBS_KEYS,
    ConstraintCosts,
    LifecycleAction,
    LifecycleState,
    PrivilegedObservations,
    TransitionRisks,
)
from rl.env import LifecycleBatteryChargingEnv
from rul_prediction.features import build_composite_rul_features, extract_zhang_discovery_features
from transition_model.deep_ensemble import (
    DeepEnsembleTransitionModel,
    migrate_legacy_22d_targets,
)
from transition_model.model import ProbabilisticTransitionModel


def _make_synthetic_dataset(n_samples: int = 32, *, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    states = np.zeros((n_samples, 10), dtype=np.float32)
    states[:, 0] = rng.uniform(85.0, 99.0, size=n_samples)  # soh
    states[:, 1] = rng.uniform(0.035, 0.06, size=n_samples)  # resistance_ohm
    states[:, 2] = rng.uniform(295.0, 305.0, size=n_samples)  # temperature_k
    states[:, 3] = rng.uniform(10.0, 400.0, size=n_samples)  # throughput_ah
    states[:, 4] = rng.uniform(0.5, 5.0, size=n_samples)  # lli_pct
    states[:, 5] = rng.uniform(0.2, 3.0, size=n_samples)  # lam_ne_pct
    states[:, 6] = rng.uniform(0.2, 2.5, size=n_samples)  # lam_pe_pct
    states[:, 7] = rng.uniform(-0.05, -0.005, size=n_samples)  # soh_trend
    states[:, 8] = rng.uniform(1e-5, 1e-4, size=n_samples)  # resistance_trend
    states[:, 9] = rng.uniform(0.0, 0.5, size=n_samples)  # uncertainty_score

    actions = rng.uniform([0.6, 0.6, 0.6, 0.5], [1.8, 1.5, 1.3, 1.0], size=(n_samples, 4)).astype(
        np.float32
    )
    next_states = states.copy()
    next_states[:, 0] -= 0.03
    next_states[:, 1] += 0.0002
    next_states[:, 2] += 1.5
    next_states[:, 3] += 2.8
    next_states[:, 4] += 0.02
    next_states[:, 5] += 0.015
    next_states[:, 6] += 0.01
    next_states[:, 9] += 0.05  # legacy datasets may vary channel 9, must be excluded from y[21]

    diagnostics = np.column_stack(
        [
            rng.uniform(0.8, 1.5, size=n_samples),
            next_states[:, 2],
            rng.uniform(4.15, 4.2, size=n_samples),
        ]
    ).astype(np.float32)
    risks = rng.uniform(0.01, 0.1, size=(n_samples, 3)).astype(np.float32)
    priv_obs = np.column_stack(
        [
            rng.uniform(-0.02, 0.12, size=n_samples),  # negative_electrode_potential_v
            rng.uniform(1e-4, 1e-3, size=n_samples),
            rng.uniform(9000.0, 14000.0, size=n_samples),
            rng.uniform(19000.0, 24000.0, size=n_samples),
            rng.uniform(0.01, 0.08, size=n_samples),
            rng.uniform(0.1, 1.5, size=n_samples),
        ]
    ).astype(np.float32)
    contexts = rng.uniform(295.0, 302.0, size=(n_samples, 1)).astype(np.float32)
    return {
        "states": states,
        "actions": actions,
        "next_states": next_states,
        "diagnostics": diagnostics,
        "risks": risks,
        "priv_obs": priv_obs,
        "contexts": contexts,
    }


def test_privileged_observations_schema_and_explicit_migration() -> None:
    assert P2D_STATE_KEYS == (
        "soh",
        "resistance_ohm",
        "temperature_k",
        "throughput_ah",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
        "soh_trend",
        "resistance_trend",
    )
    assert LIFECYCLE_STATE_KEYS == (*P2D_STATE_KEYS, "uncertainty_score")
    assert PRIVILEGED_OBS_KEYS == (
        "negative_electrode_potential_v",
        "delta_l_sei",
        "cs_surf_ne",
        "cs_surf_pe",
        "delta_phi_e",
        "delta_temp_core_surf",
    )

    priv = PrivilegedObservations(
        negative_electrode_potential_v=0.045,
        delta_l_sei=0.002,
        cs_surf_ne=11000.0,
        cs_surf_pe=21000.0,
        delta_phi_e=0.03,
        delta_temp_core_surf=0.8,
    )
    assert not hasattr(priv, "eta_plating")
    as_dict = priv.to_dict()
    assert "eta_plating" not in as_dict
    assert list(as_dict.keys()) == list(PRIVILEGED_OBS_KEYS)
    assert as_dict["negative_electrode_potential_v"] == pytest.approx(0.045)
    assert np.allclose(
        priv.to_array(),
        np.array([0.045, 0.002, 11000.0, 21000.0, 0.03, 0.8], dtype=np.float32),
    )
    roundtrip = PrivilegedObservations.from_dict(as_dict)
    assert roundtrip == priv

    legacy_dict = {
        "eta_plating": -0.025,
        "delta_l_sei": 0.003,
        "cs_surf_ne": 10000.0,
        "cs_surf_pe": 22000.0,
        "delta_phi_e": 0.04,
        "delta_temp_core_surf": 0.9,
    }
    with pytest.raises(ValueError, match="eta_plating"):
        PrivilegedObservations.from_dict(legacy_dict)
    with pytest.raises(ValueError, match="schema_version"):
        PrivilegedObservations.migrate_legacy_dict(legacy_dict, schema_version="unknown")

    migrated = PrivilegedObservations.migrate_legacy_dict(
        legacy_dict, schema_version="legacy_v1"
    )
    assert migrated.negative_electrode_potential_v == pytest.approx(-0.025)
    assert "eta_plating" not in migrated.to_dict()


def test_surrogate_21d_targets_non_negative_lli_lam_and_legacy_22d_guard(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(n_samples=32, seed=4)
    model = ProbabilisticTransitionModel({"backend": "surrogate"})
    model.fit(data)

    assert model.weights is not None and model.bias is not None
    assert model.weights.shape == (21, 21)
    assert model.bias.shape == (21,)
    assert model.residual_std.shape == (21,)

    # Negative-biased LLI/LAM deltas must be clamped to non-decreasing physical bounds.
    model.weights[:, 4] = 0.0
    model.weights[:, 5] = 0.0
    model.weights[:, 6] = 0.0
    model.bias[4] = -0.75
    model.bias[5] = -0.45
    model.bias[6] = -0.25

    state = {
        k: float(v)
        for k, v in zip(LIFECYCLE_STATE_KEYS, data["states"][0], strict=True)
    }
    out = model.step(state, data["actions"][0], context={"ambient_temperature_k": 298.15})
    assert set(out.uncertainty.keys()) == set(P2D_STATE_KEYS)
    assert "negative_electrode_potential_v" in out.priv_obs
    assert "eta_plating" not in out.priv_obs
    assert out.next_state["lli_pct"] >= state["lli_pct"]
    assert out.next_state["lam_ne_pct"] >= state["lam_ne_pct"]
    assert out.next_state["lam_pe_pct"] >= state["lam_pe_pct"]

    # Explicit target migrator drops channel index 9 (uncertainty_score delta).
    y22 = np.arange(22, dtype=np.float32).reshape(1, 22)
    y21 = migrate_legacy_22d_targets(y22, schema_version="legacy_22d_v1")
    assert y21.shape == (1, 21)
    assert y21[0, 9] == 10.0  # diagnostics[0] moved from col 10 -> col 9
    with pytest.raises(ValueError, match="schema_version"):
        migrate_legacy_22d_targets(y22, schema_version="bad")

    # Legacy 22D .npz weights are rejected by load_weights unless migrated explicitly.
    legacy_npz = tmp_path / "legacy_surrogate_22d.npz"
    w22 = np.zeros((21, 22), dtype=np.float64)
    w22[:, 16] = 0.01  # legacy priv col 0 -> col 15 after dropping idx 9
    b22 = np.arange(22, dtype=np.float64)
    r22 = np.full(22, 0.1, dtype=np.float64)
    np.savez_compressed(legacy_npz, weights=w22, bias=b22, residual_std=r22)

    reloaded = ProbabilisticTransitionModel({"backend": "surrogate"})
    with pytest.raises(ValueError, match="legacy_22d_v1"):
        reloaded.load_weights(legacy_npz)

    reloaded.load_legacy_22d_weights(legacy_npz, schema_version="legacy_22d_v1")
    assert reloaded.weights.shape == (21, 21)
    assert reloaded.bias[9] == pytest.approx(10.0)
    assert reloaded.bias[15] == pytest.approx(16.0)


def test_deep_ensemble_21d_contract_and_legacy_22d_guard(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(n_samples=24, seed=9)
    ensemble = DeepEnsembleTransitionModel(
        num_models=2,
        hidden_dim=16,
        device="cpu",
    )
    assert ensemble.output_dim == 21
    ensemble.fit(
        data,
        epochs=2,
        batch_size=12,
        seed=5,
    )
    mean_pred, std_pred = ensemble.predict_ensemble(
        data["states"][:3], data["actions"][:3], data["contexts"][:3]
    )
    assert mean_pred.shape == (3, 21)
    assert std_pred.shape == (3, 21)

    state = {
        k: float(v)
        for k, v in zip(LIFECYCLE_STATE_KEYS, data["states"][0], strict=True)
    }
    out = ensemble.step(state, data["actions"][0], context={"ambient_temperature_k": 298.15})
    assert set(out.uncertainty.keys()) == set(P2D_STATE_KEYS)
    assert "negative_electrode_potential_v" in out.priv_obs
    assert "eta_plating" not in out.priv_obs
    assert out.next_state["lli_pct"] >= 0.0
    assert out.next_state["lam_ne_pct"] >= 0.0
    assert out.next_state["lam_pe_pct"] >= 0.0

    # Save a synthetic 22-channel ensemble checkpoint and confirm load_weights refuses it.
    legacy_ensemble = DeepEnsembleTransitionModel(
        num_models=2,
        hidden_dim=16,
        output_dim=22,
        device="cpu",
    )
    legacy_ensemble.input_mean = np.zeros(21, dtype=np.float32)
    legacy_ensemble.input_std = np.ones(21, dtype=np.float32)
    legacy_ensemble.target_mean = np.zeros(22, dtype=np.float32)
    legacy_ensemble.target_std = np.ones(22, dtype=np.float32)
    legacy_ensemble.is_fitted = True
    legacy_pt = tmp_path / "legacy_ensemble_22d.pt"
    legacy_ensemble.save_weights(legacy_pt)

    fresh = DeepEnsembleTransitionModel(num_models=2, hidden_dim=16, device="cpu")
    with pytest.raises(ValueError, match="legacy_22d_v1"):
        fresh.load_weights(legacy_pt)

    fresh.load_legacy_22d_weights(legacy_pt, schema_version="legacy_22d_v1")
    assert fresh.output_dim == 21
    m2, _ = fresh.predict_ensemble(data["states"][:2], data["actions"][:2], data["contexts"][:2])
    assert m2.shape == (2, 21)


def test_env_step_does_not_leak_surrogate_into_twin_update(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(n_samples=32, seed=12)
    surrogate = ProbabilisticTransitionModel({"backend": "surrogate"})
    surrogate.fit(data)
    weights_path = tmp_path / "surrogate_21d.npz"
    surrogate.save_weights(weights_path)

    cfg = json.loads((ROOT / "configs/rl_lifecycle_config.json").read_text(encoding="utf-8"))
    cfg["transition_model"]["backend"] = "surrogate"
    cfg["transition_model"]["weights_path"] = str(weights_path)
    cfg["twin"]["uncertainty_scales"] = {
        "soh": 10.0,
        "resistance_ohm": 0.02,
        "temperature_k": 5.0,
        "throughput_ah": 200.0,
        "lli_pct": 5.0,
        "lam_ne_pct": 4.0,
        "lam_pe_pct": 4.0,
        "soh_trend": 0.05,
        "resistance_trend": 0.001,
    }
    cfg["twin"]["uncertainty_scales_version"] = "joule_p2d_test_v1"
    cfg_path = tmp_path / "env_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = LifecycleBatteryChargingEnv(str(cfg_path))
    obs0, _ = env.reset(seed=17)
    stds_prev = dict(env.belief.std)
    assert obs0[-1] == pytest.approx(env.twin.compute_uncertainty_score(stds_prev))

    action = np.array([1.2, 1.0, 0.9, 0.7], dtype=np.float32)
    for _ in range(3):
        obs_next, _, _, _, info = env.step(action)
        for key in P2D_STATE_KEYS:
            assert env.belief.std[key] > stds_prev[key]
        assert obs_next[-1] == pytest.approx(env.twin.compute_uncertainty_score(env.belief.std))
        assert env.twin.residual_model.update_counts_by_source == {}
        assert "eta_plating" not in info["privileged_observations"].to_dict()
        assert "negative_electrode_potential_v" in info["privileged_observations"].to_dict()
        stds_prev = dict(env.belief.std)

    with pytest.raises(ValueError, match="observation_source"):
        env.assimilate_real_observation({"soh": 97.5}, observation_source="surrogate")

    belief_after_rpt = env.assimilate_real_observation(
        {"soh": 97.5, "lli_pct": 2.6},
        observation_source="real_rpt",
        observation_std={"soh": 0.15, "lli_pct": 0.1},
    )
    assert belief_after_rpt.std["soh"] < stds_prev["soh"]
    assert belief_after_rpt.rpt_count == 1
    assert env.twin.residual_model.update_counts_by_source == {"real_rpt": 1}


def test_rul_features_and_degradation_audit_use_negative_electrode_potential_v() -> None:
    state = LifecycleState(
        soh=96.0,
        resistance_ohm=0.045,
        temperature_k=298.15,
        throughput_ah=50.0,
        lli_pct=1.5,
        lam_ne_pct=1.0,
        lam_pe_pct=0.8,
        soh_trend=-0.02,
        resistance_trend=1e-4,
        uncertainty_score=0.05,
    )
    priv = PrivilegedObservations(
        negative_electrode_potential_v=-0.03,
        delta_l_sei=0.002,
        cs_surf_ne=11000.0,
        cs_surf_pe=21000.0,
        delta_phi_e=0.02,
        delta_temp_core_surf=0.7,
    )
    feats = extract_zhang_discovery_features(state.to_dict(), priv.to_dict())
    assert "eta_plating" not in feats
    assert feats["negative_electrode_potential_v"] == pytest.approx(-0.03)
    assert feats["plating_severity"] == pytest.approx(0.03)

    with pytest.raises(ValueError, match="eta_plating"):
        extract_zhang_discovery_features(state.to_dict(), {"eta_plating": -0.02})

    vec = build_composite_rul_features(
        state.to_dict(),
        {"c1": 1.2, "c2": 1.0, "c3": 0.8, "c4": 0.6},
        priv.to_dict(),
        mode="critic",
    )
    assert vec.shape == (1, 20)
    assert vec[0, 10] == pytest.approx(-0.03)
    with pytest.raises(ValueError, match="eta_plating"):
        build_composite_rul_features(
            state.to_dict(),
            [1.2, 1.0, 0.8, 0.6],
            {"eta_plating": -0.02, "delta_l_sei": 0.0, "cs_surf_ne": 1.0, "cs_surf_pe": 1.0, "delta_phi_e": 0.0, "delta_temp_core_surf": 0.0},
            mode="critic",
        )

    outcomes = [
        SingleChargeOutcome(
            state=LifecycleState(soh=98.0, resistance_ohm=0.03, temperature_k=298.15, throughput_ah=10.0),
            action=LifecycleAction(
                c_rate_1=1.2 if idx == 0 else 1.5,
                c_rate_2=1.0,
                c_rate_3=0.8,
                c_rate_4=0.6,
            ),
            next_state=LifecycleState(soh=97.9, resistance_ohm=0.0301, temperature_k=299.0 + idx, throughput_ah=13.0),
            diagnostics={
                "charging_time": 1.1 if idx == 0 else 0.95,
                "temperature_k": 300.0 if idx == 0 else 303.0,
                "voltage_proxy_v": 4.2,
            },
            risks=TransitionRisks(life_damage=0.1, plating_risk=0.05, thermal_risk=0.02),
            constraints=ConstraintCosts(
                time_violation=0.0,
                temperature_violation=0.0,
                voltage_violation=0.0,
                plating_violation=0.0,
            ),
            priv_obs={
                "negative_electrode_potential_v": -0.01 if idx == 0 else 0.04,
                "delta_l_sei": 1e-4,
                "cs_surf_ne": 10000.0,
                "cs_surf_pe": 20000.0,
                "delta_phi_e": 0.02,
                "delta_temp_core_surf": 0.5,
            },
        )
        for idx in range(2)
    ]
    arrays = TransitionDatasetFactory.dataset_to_arrays(outcomes)
    assert arrays["priv_obs"][0, 0] == pytest.approx(-0.01)
    assert arrays["priv_obs"][1, 0] == pytest.approx(0.04)

    audit = audit_transition_arrays(arrays)
    assert "eta_plating_min" not in audit
    assert audit["negative_electrode_potential_v_min"] == pytest.approx(-0.01)
    assert audit["negative_electrode_potential_v_negative_count"] == 1
    assert audit["negative_electrode_potential_v_nonnegative_count"] == 1
