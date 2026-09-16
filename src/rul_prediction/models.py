"""
Machine learning models for Action-Conditioned Remaining Useful Life (RUL) Prediction.

Implements:
1. ActionConditionedRULPredictor:
   - Dual-mode input dimensioning:
     * Actor mode (14 dims): [LifecycleState (10), Action (4)]
     * Critic mode (20 dims): [LifecycleState (10), PrivilegedObservations (6), Action (4)]
   - Target formulation: log10(RUL) modeling per Severson et al. (Nature Energy 2019) or linear
   - Epistemic uncertainty quantification via dual ensemble regression
   - Model persistence (save / load)
2. NeuralRULPredictorHead:
   - PyTorch neural network head with Gaussian negative log-likelihood (NLL) loss
   - Auxiliary multi-task supervision for SAC representation learning
3. RULPredictor:
   - Gaussian Process / Random Forest baseline for cycle-level feature regression
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import build_composite_rul_features


class RULPredictor:
    """Gaussian Process / Random Forest baseline predictor for cycle-level feature inputs."""

    def __init__(self, model_type: str = "gpr"):
        self.model_type = model_type
        if model_type == "gpr":
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1)
            self.model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
        else:
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.model_type == "gpr":
            mean, std = self.model.predict(X, return_std=True)
            return mean, std
        else:
            preds = self.model.predict(X)
            return preds, np.zeros_like(preds)


class ActionConditionedRULPredictor:
    """RULrepeat head: predicts remaining life under repeated application of action protocol a_t.

    Supports both:
    - 14-dim Actor observable mode: [s_macro (10), action (4)]
    - 20-dim Critic privileged mode: [s_macro (10), priv_obs (6), action (4)]
    """

    def __init__(
        self,
        n_estimators: int = 300,
        random_state: int = 42,
        target_transform: Literal["log10", "linear"] = "log10",
        input_dim: int | None = None,
    ):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.target_transform = target_transform
        self.input_dim = input_dim

        self.mean_model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            min_samples_leaf=2,
            n_jobs=-1,
        )
        self.uncertainty_model = RandomForestRegressor(
            n_estimators=max(80, n_estimators // 3),
            random_state=random_state + 1,
            min_samples_leaf=2,
            n_jobs=-1,
        )
        self._fitted = False
        self._feature_dim = input_dim

    def fit(
        self,
        state_features: np.ndarray,
        action_features: np.ndarray | None = None,
        y_rulrepeat: np.ndarray | None = None,
        priv_obs_features: np.ndarray | None = None,
    ) -> None:
        """Fit the predictor on composite state-action features and RUL target.

        Supports two calling signatures:
        1. fit(state_features, action_features, y_rulrepeat, priv_obs_features=None)
        2. fit(X_combined, y_rulrepeat) where X_combined is shape (N, 14) or (N, 20).
        """
        if action_features is None:
            # Direct X, y signature
            X = np.asarray(state_features, dtype=float)
            y = np.asarray(y_rulrepeat, dtype=float)
        elif y_rulrepeat is None:
            # Ambiguous call
            raise ValueError("y_rulrepeat must be provided")
        else:
            X = self._join_features(state_features, action_features, priv_obs_features)
            y = np.asarray(y_rulrepeat, dtype=float)

        self._feature_dim = X.shape[1]

        # Target transform per Severson et al. (Nature Energy 2019)
        if self.target_transform == "log10":
            y_target = np.log10(np.maximum(y, 1.0))
        else:
            y_target = y

        self.mean_model.fit(X, y_target)
        train_pred = self.mean_model.predict(X)
        residual = np.abs(y_target - train_pred)
        self.uncertainty_model.fit(X, residual)
        self._fitted = True

    def predict(
        self,
        state_features: np.ndarray,
        action_features: np.ndarray | None = None,
        priv_obs_features: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict remaining useful life mean and epistemic uncertainty std.

        Returns:
        - mean: remaining cycles (strictly positive)
        - std: uncertainty standard deviation (in cycles)
        """
        if not self._fitted:
            raise RuntimeError("ActionConditionedRULPredictor must be fitted before predict().")

        if action_features is None:
            X = np.asarray(state_features, dtype=float)
            if X.ndim == 1:
                X = X.reshape(1, -1)
        else:
            X = self._join_features(state_features, action_features, priv_obs_features)

        mean_raw = self.mean_model.predict(X)
        std_raw = np.maximum(self.uncertainty_model.predict(X), 1e-6)

        if self.target_transform == "log10":
            # Invert log10 transformation:
            # y = log10(N) => N = 10^y
            # By delta method: Var(N) ≈ (N * ln(10))^2 * Var(y)
            mean_cycles = np.power(10.0, mean_raw)
            std_cycles = mean_cycles * np.log(10.0) * std_raw
            return np.maximum(mean_cycles, 1.0), np.maximum(std_cycles, 1e-3)
        else:
            return np.maximum(mean_raw, 1.0), std_raw

    @staticmethod
    def _join_features(
        state_features: np.ndarray,
        action_features: np.ndarray,
        priv_obs_features: np.ndarray | None = None,
    ) -> np.ndarray:
        return build_composite_rul_features(
            state_features=state_features,
            action_features=action_features,
            priv_obs_features=priv_obs_features,
            mode="auto",
        )

    def save(self, filepath: str | Path) -> None:
        """Serialize fitted model to disk."""
        if not self._fitted:
            raise RuntimeError("Cannot save unfitted model.")
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean_model": self.mean_model,
            "uncertainty_model": self.uncertainty_model,
            "n_estimators": self.n_estimators,
            "random_state": self.random_state,
            "target_transform": self.target_transform,
            "_feature_dim": self._feature_dim,
            "_fitted": self._fitted,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, filepath: str | Path) -> ActionConditionedRULPredictor:
        """Load serialized model from disk."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        payload = joblib.load(path)
        inst = cls(
            n_estimators=payload["n_estimators"],
            random_state=payload["random_state"],
            target_transform=payload["target_transform"],
            input_dim=payload.get("_feature_dim"),
        )
        inst.mean_model = payload["mean_model"]
        inst.uncertainty_model = payload["uncertainty_model"]
        inst._feature_dim = payload.get("_feature_dim")
        inst._fitted = payload["_fitted"]
        return inst


class NeuralRULPredictorHead(nn.Module):
    """PyTorch neural network head for action-conditioned RUL prediction.

    Can be deployed standalone or connected as an auxiliary representation head
    to SAC's shared state encoder.
    """

    def __init__(
        self,
        input_dim: int = 14,
        hidden_dim: int = 128,
        target_transform: Literal["log10", "linear"] = "log10",
    ):
        super().__init__()
        self.input_dim = input_dim
        self.target_transform = target_transform

        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, 1)
        self.log_std_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (mean, std)."""
        h = self.backbone(x)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), -4.0, 2.0)
        std = torch.exp(log_std)
        return mean, std

    def compute_nll_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute Gaussian negative log-likelihood (NLL) loss.

        y: ground truth RUL cycles, shape (B, 1) or (B,)
        """
        if y.ndim == 1:
            y = y.unsqueeze(-1)

        if self.target_transform == "log10":
            target = torch.log10(torch.clamp(y, min=1.0))
        else:
            target = y

        mean, std = self(x)
        var = std.pow(2)
        nll = 0.5 * (((target - mean).pow(2) / var) + 2.0 * torch.log(std))
        return nll.mean()

    def predict_cycles(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict remaining useful life in physical cycle units."""
        self.eval()
        with torch.no_grad():
            mean_raw, std_raw = self(x)
            if self.target_transform == "log10":
                mean_cycles = torch.pow(10.0, mean_raw)
                std_cycles = mean_cycles * np.log(10.0) * std_raw
                return torch.clamp(mean_cycles, min=1.0), torch.clamp(std_cycles, min=1e-3)
            else:
                return torch.clamp(mean_raw, min=1.0), std_raw
