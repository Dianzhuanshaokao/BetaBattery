"""
Unit tests for Asymmetric SAC-Lagrangian Reinforcement Learning Agent.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from rl.agent import (
    AsymmetricSACLagrangianAgent,
    GaussianActor,
    LagrangianMultiplier,
    MultiLagrangianMultiplier,
    TwinQCritic,
)
from rl.replay_buffer import AsymmetricReplayBuffer


def test_asymmetric_replay_buffer():
    buf = AsymmetricReplayBuffer(capacity=50, obs_dim=10, priv_dim=6, action_dim=4, cost_dim=4, seed=42)
    assert len(buf) == 0

    obs = np.ones(10, dtype=np.float32)
    priv = np.zeros(6, dtype=np.float32)
    act = np.array([1.5, 1.0, 0.5, 0.4], dtype=np.float32)
    next_obs = obs * 0.99
    next_priv = priv + 0.1

    for i in range(10):
        cost_vec = np.array([0.01 * i, 0.02 * i, 0.0, 0.05 * i], dtype=np.float32)
        buf.add(obs, priv, act, reward=-0.01 * i, cost=cost_vec, next_obs=next_obs, next_priv_obs=next_priv, done=False)

    assert len(buf) == 10
    batch = buf.sample(batch_size=4)
    assert batch["obs"].shape == (4, 10)
    assert batch["priv_obs"].shape == (4, 6)
    assert batch["actions"].shape == (4, 4)
    assert batch["rewards"].shape == (4, 1)
    assert batch["costs"].shape == (4, 4)
    assert batch["next_obs"].shape == (4, 10)
    assert batch["next_priv_obs"].shape == (4, 6)
    assert batch["dones"].shape == (4, 1)

    # Also test cost_dim=1
    buf1 = AsymmetricReplayBuffer(capacity=50, obs_dim=10, priv_dim=6, action_dim=4, cost_dim=1, seed=42)
    buf1.add(obs, priv, act, reward=-0.01, cost=0.05, next_obs=next_obs, next_priv_obs=next_priv, done=False)
    batch1 = buf1.sample(batch_size=1)
    assert batch1["costs"].shape == (1, 1)


def test_replay_buffer_offline_loading(tmp_path: Path):
    npz_file = tmp_path / "dummy_trans.npz"
    np.savez(
        npz_file,
        states=np.ones((5, 10), dtype=np.float32),
        actions=np.ones((5, 4), dtype=np.float32),
        next_states=np.ones((5, 10), dtype=np.float32) * 0.99,
        diagnostics=np.ones((5, 3), dtype=np.float32),
        risks=np.ones((5, 3), dtype=np.float32) * 0.01,
    )

    buf = AsymmetricReplayBuffer(capacity=100, obs_dim=10, priv_dim=6, action_dim=4)
    count = buf.load_offline_dataset(npz_file)
    assert count == 5
    assert len(buf) == 5


def test_gaussian_actor_action_bounds():
    low = np.array([0.5, 0.5, 0.5, 0.4], dtype=np.float32)
    high = np.array([2.5, 2.0, 1.5, 1.0], dtype=np.float32)
    actor = GaussianActor(obs_dim=10, action_dim=4, action_low=low, action_high=high)

    obs = torch.randn(8, 10)
    action, log_prob = actor.sample(obs)

    assert action.shape == (8, 4)
    assert log_prob.shape == (8, 1)

    # Check that sampled actions strictly respect physical bounds
    act_np = action.detach().numpy()
    for i in range(4):
        assert np.all(act_np[:, i] >= low[i] - 1e-5)
        assert np.all(act_np[:, i] <= high[i] + 1e-5)

    det_action = actor.act_deterministic(obs).detach().numpy()
    for i in range(4):
        assert np.all(det_action[:, i] >= low[i] - 1e-5)
        assert np.all(det_action[:, i] <= high[i] + 1e-5)


def test_twin_q_critic_forward():
    critic = TwinQCritic(obs_dim=10, priv_dim=6, action_dim=4, hidden_dim=64)
    obs = torch.randn(4, 10)
    priv = torch.randn(4, 6)
    action = torch.randn(4, 4)

    q1, q2 = critic(obs, priv, action)
    assert q1.shape == (4, 1)
    assert q2.shape == (4, 1)


def test_asymmetric_sac_agent_update_step():
    agent = AsymmetricSACLagrangianAgent(
        obs_dim=10,
        priv_dim=6,
        action_dim=4,
        lr=1e-3,
        init_lambda=1.0,
        cost_limit=0.05,
    )

    batch = {
        "obs": torch.randn(16, 10),
        "priv_obs": torch.randn(16, 6),
        "actions": torch.rand(16, 4) * 2.0,
        "rewards": torch.randn(16, 1) * -0.01,
        "costs": torch.rand(16, 1) * 0.1,
        "next_obs": torch.randn(16, 10),
        "next_priv_obs": torch.randn(16, 6),
        "dones": torch.zeros(16, 1),
    }

    metrics = agent.update_parameters(batch)
    assert "critic_loss" in metrics
    assert "cost_critic_loss" in metrics
    assert "actor_loss" in metrics
    assert "alpha" in metrics
    assert "lambda" in metrics
    assert metrics["lambda"] >= 0.0
    assert metrics["alpha"] > 0.0


def test_agent_save_and_load(tmp_path: Path):
    save_file = tmp_path / "sac_agent.pt"
    agent = AsymmetricSACLagrangianAgent(obs_dim=10, priv_dim=6, action_dim=4)
    agent.save(save_file)
    assert save_file.exists()

    agent2 = AsymmetricSACLagrangianAgent(obs_dim=10, priv_dim=6, action_dim=4)
    agent2.load(save_file)
    assert torch.allclose(agent.actor.mean_head.weight, agent2.actor.mean_head.weight)


def test_multi_lagrangian_multiplier_vector():
    # 4 channels: time, temp, volt, plate
    init_lambdas = [1.0, 2.0, 0.5, 3.0]
    limits = [0.05, 0.08, 0.02, 0.10]
    mult = MultiLagrangianMultiplier(
        n_channels=4,
        init_lambda=init_lambdas,
        max_lambda=50.0,
        cost_limits=limits,
    )

    val = mult.val
    assert val.shape == (4,)
    assert np.allclose(val.detach().numpy(), init_lambdas, atol=1e-3)

    # Test gradient behavior when costs violate budget on channels 0 and 3
    # Channel 0: cost 0.20 > limit 0.05 (violation -> lambda should increase)
    # Channel 1: cost 0.01 < limit 0.08 (safe -> lambda should decrease)
    costs = torch.tensor([0.20, 0.01, 0.02, 0.30], dtype=torch.float32)
    margin = costs - mult.cost_limits
    loss = -(mult.log_lambdas * margin).sum()

    loss.backward()
    grad = mult.log_lambdas.grad
    assert grad[0] < 0.0  # gradient of loss wrt log_lambda is negative, so SGD increases lambda
    assert grad[1] > 0.0  # gradient of loss wrt log_lambda is positive, so SGD decreases lambda


def test_twin_q_critic_multichannel():
    critic = TwinQCritic(obs_dim=10, priv_dim=6, action_dim=4, hidden_dim=64, out_dim=4)
    obs = torch.randn(5, 10)
    priv = torch.randn(5, 6)
    action = torch.randn(5, 4)

    qc1, qc2 = critic(obs, priv, action)
    assert qc1.shape == (5, 4)
    assert qc2.shape == (5, 4)


def test_asymmetric_sac_multi_channel_update():
    # 4-channel cost limits
    cost_limits = [0.05, 0.05, 0.05, 0.05]
    agent = AsymmetricSACLagrangianAgent(
        obs_dim=10,
        priv_dim=6,
        action_dim=4,
        cost_dim=4,
        init_lambda=[1.0, 1.0, 1.0, 1.0],
        cost_limit=cost_limits,
    )

    batch = {
        "obs": torch.randn(16, 10),
        "priv_obs": torch.randn(16, 6),
        "actions": torch.rand(16, 4) * 2.0,
        "rewards": torch.randn(16, 1) * -0.01,
        "costs": torch.rand(16, 4) * 0.1,  # 4-channel costs
        "next_obs": torch.randn(16, 10),
        "next_priv_obs": torch.randn(16, 6),
        "dones": torch.zeros(16, 1),
    }

    metrics = agent.update_parameters(batch)
    assert "cost_critic_loss" in metrics
    assert "lambda_time" in metrics
    assert "lambda_temp" in metrics
    assert "lambda_volt" in metrics
    assert "lambda_plate" in metrics
    assert "cost_q_mean_time" in metrics
