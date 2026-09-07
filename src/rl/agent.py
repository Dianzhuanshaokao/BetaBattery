"""
Asymmetric SAC-Lagrangian Reinforcement Learning Agent for AlphaLIB.

Implements:
1. Asymmetric Actor: Policy π(a|o) observes ONLY macro BMS features o_t.
2. Twin Task Critics: Q1, Q2 observe [o_t, p_t, a_t] with privileged P2D features p_t.
3. Twin Cost Critics: QC1, QC2 estimate cumulative constraint costs (time, temperature, plating).
4. Adaptive Lagrangian Multiplier: Dual variable λ dynamically balances reward vs safety.
5. Automatic Entropy Temperature Tuning: Alpha α automatically scales exploration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


class GaussianActor(nn.Module):
    """Macro-state Gaussian policy network with Tanh squashing and explicit action bounds."""

    def __init__(
        self,
        obs_dim: int = 10,
        action_dim: int = 3,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        if action_low is None:
            action_low = np.array([0.5, 0.4, 0.2], dtype=np.float32)
        if action_high is None:
            action_high = np.array([2.5, 2.0, 1.5], dtype=np.float32)

        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32))

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        u = dist.rsample()  # Reparameterized sample
        a_tanh = torch.tanh(u)

        # Rescale from [-1, 1] to [action_low, action_high]
        action = self.action_low + 0.5 * (a_tanh + 1.0) * (self.action_high - self.action_low)

        # Log prob correction for Tanh squashing: log(1 - tanh^2(u) + eps)
        log_prob = dist.log_prob(u) - torch.log(1.0 - a_tanh.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self(obs)
        a_tanh = torch.tanh(mean)
        return self.action_low + 0.5 * (a_tanh + 1.0) * (self.action_high - self.action_low)


class TwinQCritic(nn.Module):
    """Twin Q-network taking combined macro + privileged state and action."""

    def __init__(self, obs_dim: int = 10, priv_dim: int = 6, action_dim: int = 3, hidden_dim: int = 256):
        super().__init__()
        in_dim = obs_dim + priv_dim + action_dim

        self.q1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs: torch.Tensor, priv_obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, priv_obs, action], dim=-1)
        return self.q1(x), self.q2(x)


class LagrangianMultiplier(nn.Module):
    """Adaptive dual parameter lambda >= 0 optimized via gradient ascent on constraint margin."""

    def __init__(self, init_lambda: float = 1.0, max_lambda: float = 100.0, cost_limit: float = 0.05):
        super().__init__()
        self.log_lambda = nn.Parameter(torch.tensor(np.log(max(init_lambda, 1e-4)), dtype=torch.float32))
        self.max_lambda = float(max_lambda)
        self.cost_limit = float(cost_limit)

    @property
    def val(self) -> torch.Tensor:
        return torch.clamp(self.log_lambda.exp(), 0.0, self.max_lambda)


class AsymmetricSACLagrangianAgent:
    """Asymmetric SAC-Lagrangian Reinforcement Learning Agent for AlphaLIB."""

    def __init__(
        self,
        obs_dim: int = 10,
        priv_dim: int = 6,
        action_dim: int = 3,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        init_alpha: float = 0.2,
        init_lambda: float = 1.0,
        cost_limit: float = 0.05,
        device: str | torch.device = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.cost_limit = float(cost_limit)

        # Actor
        self.actor = GaussianActor(
            obs_dim=obs_dim,
            action_dim=action_dim,
            action_low=action_low,
            action_high=action_high,
        ).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        # Twin Task Critics (Damage Value)
        self.critic = TwinQCritic(obs_dim=obs_dim, priv_dim=priv_dim, action_dim=action_dim).to(self.device)
        self.critic_target = TwinQCritic(obs_dim=obs_dim, priv_dim=priv_dim, action_dim=action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # Twin Cost Critics (Safety & Time Violation Value)
        self.cost_critic = TwinQCritic(obs_dim=obs_dim, priv_dim=priv_dim, action_dim=action_dim).to(self.device)
        self.cost_critic_target = TwinQCritic(obs_dim=obs_dim, priv_dim=priv_dim, action_dim=action_dim).to(self.device)
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        self.cost_critic_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=lr)

        # Entropy temperature alpha
        self.target_entropy = -float(action_dim)
        self.log_alpha = nn.Parameter(torch.tensor(np.log(init_alpha), dtype=torch.float32, device=self.device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)

        # Lagrangian Multiplier lambda
        self.lagrangian = LagrangianMultiplier(init_lambda=init_lambda, cost_limit=cost_limit).to(self.device)
        self.lambda_optimizer = torch.optim.Adam([self.lagrangian.log_lambda], lr=lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @property
    def lam(self) -> torch.Tensor:
        return self.lagrangian.val

    def select_action(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action from macro observation vector."""
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            if deterministic:
                action = self.actor.act_deterministic(obs_t)
            else:
                action, _ = self.actor.sample(obs_t)
            return action.squeeze(0).cpu().numpy()

    def update_parameters(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Perform one training update step using batch of asymmetric transitions."""
        obs = batch["obs"]
        priv_obs = batch["priv_obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        costs = batch["costs"]
        next_obs = batch["next_obs"]
        next_priv_obs = batch["next_priv_obs"]
        dones = batch["dones"]

        # -------------------------------------------------------------
        # 1. Update Twin Task Critic Q(o, p, a)
        # -------------------------------------------------------------
        with torch.no_grad():
            next_actions, next_log_prob = self.actor.sample(next_obs)
            target_q1, target_q2 = self.critic_target(next_obs, next_priv_obs, next_actions)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_prob
            q_target = rewards + (1.0 - dones) * self.gamma * target_q

        current_q1, current_q2 = self.critic(obs, priv_obs, actions)
        critic_loss = F.mse_loss(current_q1, q_target) + F.mse_loss(current_q2, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # -------------------------------------------------------------
        # 2. Update Twin Cost Critic QC(o, p, a)
        # -------------------------------------------------------------
        with torch.no_grad():
            target_qc1, target_qc2 = self.cost_critic_target(next_obs, next_priv_obs, next_actions)
            # Use maximum for conservative cost overestimation
            target_qc = torch.max(target_qc1, target_qc2)
            qc_target = costs + (1.0 - dones) * self.gamma * target_qc

        current_qc1, current_qc2 = self.cost_critic(obs, priv_obs, actions)
        cost_critic_loss = F.mse_loss(current_qc1, qc_target) + F.mse_loss(current_qc2, qc_target)

        self.cost_critic_optimizer.zero_grad()
        cost_critic_loss.backward()
        self.cost_critic_optimizer.step()

        # -------------------------------------------------------------
        # 3. Update Macro Actor pi(a | o)
        # -------------------------------------------------------------
        sampled_actions, log_prob = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, priv_obs, sampled_actions)
        min_q_pi = torch.min(q1_pi, q2_pi)

        qc1_pi, qc2_pi = self.cost_critic(obs, priv_obs, sampled_actions)
        max_qc_pi = torch.max(qc1_pi, qc2_pi)

        # Lagrangian Objective: Maximize Reward - lambda * Cost + alpha * Entropy
        lam_val = self.lam.detach()
        actor_loss = (self.alpha.detach() * log_prob - min_q_pi + lam_val * max_qc_pi).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # -------------------------------------------------------------
        # 4. Update Entropy Temperature alpha
        # -------------------------------------------------------------
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # -------------------------------------------------------------
        # 5. Update Lagrangian Multiplier lambda
        # -------------------------------------------------------------
        # When Cost > limit, increases lambda; when Cost < limit, relaxes lambda
        cost_margin = (max_qc_pi.detach().mean() - self.cost_limit)
        lambda_loss = -self.lagrangian.log_lambda * cost_margin

        self.lambda_optimizer.zero_grad()
        lambda_loss.backward()
        self.lambda_optimizer.step()

        # -------------------------------------------------------------
        # 6. Soft Update Target Networks
        # -------------------------------------------------------------
        self._soft_update(self.critic_target, self.critic)
        self._soft_update(self.cost_critic_target, self.cost_critic)

        return {
            "critic_loss": float(critic_loss.item()),
            "cost_critic_loss": float(cost_critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha_loss": float(alpha_loss.item()),
            "lambda_loss": float(lambda_loss.item()),
            "alpha": float(self.alpha.item()),
            "lambda": float(self.lam.item()),
            "q_mean": float(min_q_pi.mean().item()),
            "cost_q_mean": float(max_qc_pi.mean().item()),
        }

    def _soft_update(self, target_net: nn.Module, source_net: nn.Module) -> None:
        for target_param, source_param in zip(target_net.parameters(), source_net.parameters()):
            target_param.data.copy_(self.tau * source_param.data + (1.0 - self.tau) * target_param.data)

    def save(self, path: str | Path) -> None:
        """Save agent network weights and parameters."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "cost_critic": self.cost_critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "log_lambda": self.lagrangian.log_lambda.detach().cpu(),
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        """Load agent network weights and parameters."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.cost_critic.load_state_dict(checkpoint["cost_critic"])
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.cost_critic_target.load_state_dict(self.cost_critic.state_dict())
        self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        self.lagrangian.log_lambda.data.copy_(checkpoint["log_lambda"].to(self.device))
