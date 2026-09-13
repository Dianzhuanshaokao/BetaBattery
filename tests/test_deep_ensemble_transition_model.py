"""
Unit and integration tests for DeepEnsembleTransitionModel.
"""

import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch

from degradation.data_factory import TransitionDatasetFactory
from lifecycle.contracts import LifecycleAction, LifecycleState
from transition_model.deep_ensemble import DeepEnsembleTransitionModel, SingleMLPModel
from transition_model.model import ProbabilisticTransitionModel


def test_deep_ensemble_architecture_initialization():
    model = DeepEnsembleTransitionModel(
        num_models=5,
        hidden_dim=64,
        input_dim=18,
        output_dim=22,
    )
    assert len(model.models) == 5
    assert isinstance(model.models[0], SingleMLPModel)

    # Verify that ensemble members have distinct randomly initialized weights
    w0 = model.models[0].net[0].weight.data
    w1 = model.models[1].net[0].weight.data
    assert not torch.allclose(w0, w1)
    assert model.is_fitted is False


def test_deep_ensemble_fit_predict_and_uncertainty():
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:40] for k in raw.files}

    ensemble = DeepEnsembleTransitionModel(
        num_models=5,
        hidden_dim=64,
        device="cpu",
    )

    loss = ensemble.fit(data_arrays, epochs=20, lr=5e-3, batch_size=16)
    assert ensemble.is_fitted is True
    assert loss >= 0.0
    assert ensemble.target_mean[14] == pytest.approx(float(data_arrays["risks"][:, 1].mean()))
    assert ensemble.target_mean[16] == pytest.approx(float(data_arrays["priv_obs"][:, 0].mean()))

    state = LifecycleState(
        soh=95.0,
        resistance_ohm=0.035,
        temperature_k=300.0,
        throughput_ah=100.0,
        lli_pct=2.0,
        lam_ne_pct=1.5,
        lam_pe_pct=1.0,
        soh_trend=-0.02,
        resistance_trend=1e-5,
        uncertainty_score=0.05,
    )
    action = LifecycleAction(c_rate_1=1.5, c_rate_2=1.0, c_rate_3=0.5, c_rate_4=0.4)

    out = ensemble.step_contract(state=state, action=action)

    assert isinstance(out.next_state, dict)
    assert out.next_state["soh"] <= state.soh + 1e-4  # Physical monotonic capacity degradation
    assert out.next_state["resistance_ohm"] >= state.resistance_ohm - 1e-4
    assert "life_damage" in out.risks
    assert "plating_risk" in out.risks
    assert "thermal_risk" in out.risks
    assert "charging_time" in out.diagnostics
    assert "temperature_k" in out.diagnostics
    assert "voltage_proxy_v" in out.diagnostics
    assert out.priv_obs is not None
    assert len(out.priv_obs) == 6
    assert "eta_plating" in out.priv_obs

    # Epistemic uncertainty check across ensemble members
    assert "soh" in out.uncertainty
    assert out.uncertainty["soh"] >= 0.0
    assert out.next_state["uncertainty_score"] >= 0.0


def test_deep_ensemble_save_and_load(tmp_path: Path):
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:30] for k in raw.files}

    ensemble = DeepEnsembleTransitionModel(num_models=4, hidden_dim=64, device="cpu")
    ensemble.fit(data_arrays, epochs=15, batch_size=16)

    state = LifecycleState(soh=92.0, resistance_ohm=0.04, temperature_k=302.0, throughput_ah=250.0)
    action = LifecycleAction(c_rate_1=1.2, c_rate_2=0.9, c_rate_3=0.6, c_rate_4=0.5)
    out1 = ensemble.step_contract(state=state, action=action)

    weights_path = tmp_path / "deep_ensemble_weights.pt"
    ensemble.save_weights(weights_path)
    assert weights_path.exists()

    new_ensemble = DeepEnsembleTransitionModel(weights_path=weights_path, device="cpu")
    assert new_ensemble.is_fitted is True
    assert len(new_ensemble.models) == 4

    out2 = new_ensemble.step_contract(state=state, action=action)
    assert np.isclose(out1.next_state["soh"], out2.next_state["soh"], atol=1e-3)
    assert np.isclose(out1.diagnostics["charging_time"], out2.diagnostics["charging_time"], atol=1e-3)


def test_loaded_weights_preserve_runtime_physics_config(tmp_path: Path):
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:12] for k in raw.files}

    fitted = DeepEnsembleTransitionModel(config={"i_cut_fixed_a": 0.15}, num_models=2, hidden_dim=16)
    fitted.fit(data_arrays, epochs=2, batch_size=4)
    weights_path = tmp_path / "runtime_config.pt"
    fitted.save_weights(weights_path)

    loaded = DeepEnsembleTransitionModel(
        config={"i_cut_fixed_a": 0.20},
        weights_path=weights_path,
    )
    state = LifecycleState(soh=95.0, resistance_ohm=0.035, temperature_k=300.0, throughput_ah=10.0)
    action = LifecycleAction(1.5, 1.0, 0.8, 0.5)
    output = loaded.step_contract(state, action)
    assert output.diagnostics["i_cut_a"] == 0.20
    assert "t_max_k" in output.diagnostics


def test_probabilistic_transition_model_deep_ensemble_backend(tmp_path: Path):
    physics_npz = Path(__file__).resolve().parents[1] / "results/transition_data/oxford_transitions_physics.npz"
    raw = np.load(physics_npz)
    data_arrays = {k: raw[k][:25] for k in raw.files}

    model = ProbabilisticTransitionModel(
        config={
            "backend": "deep_ensemble",
            "num_models": 3,
            "hidden_dim": 32,
            "soc_intervals": [0.2, 0.2, 0.2, 0.2],
        }
    )

    model.fit(data_arrays, epochs=10, batch_size=8)
    assert model.is_fitted is True

    state = LifecycleState(soh=98.0, resistance_ohm=0.031, temperature_k=298.15, throughput_ah=10.0)
    action = LifecycleAction(c_rate_1=1.8, c_rate_2=1.2, c_rate_3=0.6, c_rate_4=0.5)
    out = model.step_contract(state=state, action=action)

    assert out.next_state["soh"] < 98.5
    assert "plating_risk" in out.risks
    assert "uncertainty_score" in out.next_state
