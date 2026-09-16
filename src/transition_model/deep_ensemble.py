from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

if TYPE_CHECKING:
    from lifecycle.contracts import LifecycleAction, LifecycleState
    from transition_model.model import TransitionOutput


class SingleMLPModel(nn.Module):
    """Single Multi-Layer Perceptron member within the Deep Ensemble."""

    def __init__(self, input_dim: int = 21, hidden_dim: int = 128, output_dim: int = 16):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepEnsembleTransitionModel:
    """Deep Ensemble Transition Surrogate Model approximating P2D cell dynamics.
    
    Adheres to AlphaLIB specifications:
    - Composed of 5 ~ 10 independently trained MLP networks.
    - Input: 21-dim feature vector (10 state channels + 4 MSCC C-rates + 4 C-rate squared
      + avg_c + avg_c_sq + 1 ambient-temperature context).
    - Output: 16 target channels (10 delta states Delta s + 3 diagnostics + 3 risks).
    - Prediction: Ensemble mean provides expected next state, diagnostics, and risks;
      Ensemble variance/standard deviation quantifies epistemic uncertainty.
    """

    _state_keys = [
        "soh",
        "resistance_ohm",
        "temperature_k",
        "throughput_ah",
        "lli_pct",
        "lam_ne_pct",
        "lam_pe_pct",
        "soh_trend",
        "resistance_trend",
        "uncertainty_score",
    ]

    def __init__(
        self,
        num_models: int = 5,
        hidden_dim: int = 128,
        input_dim: int = 21,
        output_dim: int = 22,
        device: str | torch.device = "cpu",
        config: dict[str, Any] | None = None,
        weights_path: str | Path | None = None,
    ):
        self.num_models = int(num_models)
        self.hidden_dim = int(hidden_dim)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.device = torch.device(device)
        self.config = dict(config or {})

        self.models: list[SingleMLPModel] = [
            SingleMLPModel(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.output_dim).to(self.device)
            for _ in range(self.num_models)
        ]

        self.input_mean: np.ndarray | None = None
        self.input_std: np.ndarray | None = None
        self.target_mean: np.ndarray | None = None
        self.target_std: np.ndarray | None = None
        self.is_fitted: bool = False

        if weights_path is not None:
            self.load_weights(weights_path)

    @classmethod
    def _extract_features(
        cls,
        states: np.ndarray,
        actions: np.ndarray,
        contexts: np.ndarray | None = None,
    ) -> np.ndarray:
        """Construct nonlinear polynomial feature expansion from state and action arrays."""
        states = np.asarray(states, dtype=float)
        actions = np.asarray(actions, dtype=float)
        if states.ndim == 1:
            states = states.reshape(1, -1)
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        if actions.shape[1] != 4:
            raise ValueError(f"DeepEnsembleTransitionModel requires exactly 4 action values, got {actions.shape[1]}")
        if contexts is None:
            contexts = np.full((states.shape[0], 1), 298.15, dtype=float)
        contexts = np.asarray(contexts, dtype=float)
        if contexts.ndim == 1:
            contexts = contexts.reshape(-1, 1)
        if contexts.shape != (states.shape[0], 1):
            raise ValueError(f"DeepEnsembleTransitionModel requires contexts shape (N, 1), got {contexts.shape}")

        c_rates = actions
        avg_c = np.mean(c_rates, axis=1, keepdims=True)
        avg_c_sq = np.mean(c_rates**2, axis=1, keepdims=True)
        c_sq = c_rates**2

        return np.concatenate([states, c_rates, c_sq, avg_c, avg_c_sq, contexts], axis=1)

    def fit(
        self,
        data_or_states: dict[str, np.ndarray] | np.ndarray,
        *args,
        epochs: int = 35,
        lr: float = 2e-3,
        batch_size: int = 32,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> float:
        priv_obs = None
        if isinstance(data_or_states, dict):
            states = data_or_states["states"]
            actions = data_or_states["actions"]
            next_states = data_or_states["next_states"]
            diagnostics = data_or_states["diagnostics"]
            risks = data_or_states["risks"].copy()
            contexts = data_or_states.get("contexts")
            if "priv_obs" in data_or_states and data_or_states["priv_obs"].shape[1] > 0:
                priv_obs = data_or_states["priv_obs"]
        else:
            states = data_or_states
            actions = args[0]
            next_states = args[1]
            diagnostics = args[2]
            risks = args[3]
            contexts = args[5] if len(args) > 5 else None
            if len(args) > 4:
                priv_obs = args[4]

        if priv_obs is None or np.asarray(priv_obs).ndim != 2 or np.asarray(priv_obs).shape[1] != 6:
            raise ValueError("DeepEnsembleTransitionModel requires six privileged physics targets")

        # Targets: 10 state deltas + 3 diagnostics + 3 risks + (6 priv_obs if available)
        state_deltas = next_states - states
        target_list = [state_deltas, diagnostics, risks]
        if priv_obs is not None and priv_obs.shape[1] == 6:
            target_list.append(priv_obs)
        targets = np.concatenate(target_list, axis=1)

        features = self._extract_features(states, actions, contexts)
        n_samples, feat_dim = features.shape
        target_dim = targets.shape[1]
        if feat_dim != self.input_dim or target_dim != self.output_dim:
            self.input_dim = feat_dim
            self.output_dim = target_dim
            self.models = [
                SingleMLPModel(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.output_dim).to(self.device)
                for _ in range(self.num_models)
            ]

        # Compute and store normalization statistics
        self.input_mean = np.mean(features, axis=0)
        self.input_std = np.std(features, axis=0)
        self.input_std[self.input_std < 1e-6] = 1.0

        self.target_mean = np.mean(targets, axis=0)
        self.target_std = np.std(targets, axis=0)
        self.target_std[self.target_std < 1e-6] = 1.0

        # Normalized arrays
        X_norm = (features - self.input_mean) / self.input_std
        Y_norm = (targets - self.target_mean) / self.target_std

        X_tensor = torch.as_tensor(X_norm, dtype=torch.float32, device=self.device)
        Y_tensor = torch.as_tensor(Y_norm, dtype=torch.float32, device=self.device)

        criterion = nn.MSELoss()
        losses = []

        rng = np.random.default_rng(seed)
        for i, model in enumerate(self.models):
            model.train()
            optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

            # Independent bootstrap sample or random permutation for each member
            member_indices = rng.integers(0, n_samples, size=n_samples)
            member_X = X_tensor[member_indices]
            member_Y = Y_tensor[member_indices]

            final_loss = 0.0
            for epoch in range(epochs):
                permutation = torch.randperm(n_samples)
                epoch_loss = 0.0
                n_batches = 0

                for start_idx in range(0, n_samples, batch_size):
                    batch_idx = permutation[start_idx : start_idx + batch_size]
                    bx, by = member_X[batch_idx], member_Y[batch_idx]

                    optimizer.zero_grad()
                    pred = model(bx)
                    loss = criterion(pred, by)
                    loss.backward()
                    optimizer.step()

                    epoch_loss += loss.item()
                    n_batches += 1

                final_loss = epoch_loss / max(n_batches, 1)

            losses.append(final_loss)

        self.is_fitted = True
        return float(np.mean(losses))

    def predict_ensemble(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        contexts: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run forward inference across all ensemble members.
        
        Returns:
            mean: Shape (N, 22) - expected delta states, diagnostics, risks, and privileged physics.
            std: Shape (N, 22) - epistemic uncertainty standard deviation.
        """
        if not self.is_fitted or self.input_mean is None or self.target_mean is None:
            raise RuntimeError("DeepEnsembleTransitionModel must be fitted before predict_ensemble.")

        features = self._extract_features(states, actions, contexts)
        if features.shape[1] != self.input_mean.shape[0]:
            raise RuntimeError(
                "Transition checkpoint feature dimension is incompatible with the required "
                "ambient-temperature context; retrain the surrogate on contexts [N,1]"
            )

        X_norm = (features - self.input_mean) / self.input_std
        X_tensor = torch.as_tensor(X_norm, dtype=torch.float32, device=self.device)

        preds = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                pred_norm = model(X_tensor).cpu().numpy()
                pred = pred_norm * self.target_std + self.target_mean
                preds.append(pred)

        # Shape: (num_models, N, 22)
        preds_stacked = np.stack(preds, axis=0)
        mean = np.mean(preds_stacked, axis=0)
        std = np.std(preds_stacked, axis=0)
        return mean, std

    def step(
        self,
        state: dict[str, float],
        action: np.ndarray,
        context: dict[str, float] | None = None,
    ) -> Any:
        """Step transition model given dict state and action array, returning TransitionOutput."""
        from transition_model.model import TransitionOutput

        context = context or {}
        c_rates = np.asarray(action, dtype=float)
        i_cut = float(self.config.get("i_cut_fixed_a", 0.15))

        state_vec = np.array([float(state.get(k, 0.0)) for k in self._state_keys], dtype=float).reshape(1, -1)
        action_vec = c_rates.reshape(1, -1)
        context_vec = np.asarray(
            [[float(context.get("ambient_temperature_k", state.get("temperature_k", 298.15)))]],
            dtype=float,
        )

        mean_pred, std_pred = self.predict_ensemble(state_vec, action_vec, context_vec)
        mean_pred = mean_pred[0]
        std_pred = std_pred[0]

        # Delta increments for 10 state channels
        delta_s = mean_pred[:10]
        next_state_vec = state_vec[0] + delta_s

        # Monotonic capacity degradation & resistance growth constraints
        curr_soh = float(state.get("soh", 100.0))
        next_state_vec[0] = min(curr_soh, max(0.0, float(next_state_vec[0])))
        curr_r = float(state.get("resistance_ohm", 0.03))
        next_state_vec[1] = max(curr_r, float(next_state_vec[1]))
        next_state_vec[2] = max(273.15, float(next_state_vec[2]))  # Temperature K
        next_state_vec[3] = max(float(state.get("throughput_ah", 0.0)), float(next_state_vec[3]))
        for idx in range(4, 7):
            next_state_vec[idx] = max(0.0, float(next_state_vec[idx]))

        # Normalized epistemic uncertainty score
        uncertainty_score = float(np.mean(std_pred[:10]))
        next_state_vec[9] = uncertainty_score

        next_state = {k: float(next_state_vec[idx]) for idx, k in enumerate(self._state_keys)}

        diagnostics = {
            "charging_time": max(0.1, float(mean_pred[10])),
            "temperature_k": float(mean_pred[11]),
            "t_max_k": float(mean_pred[11]),
            "voltage_proxy_v": float(np.clip(mean_pred[12], 2.5, 4.35)),
            "avg_c_rate": float(np.mean(c_rates)),
            "i_cut_a": i_cut,
        }
        if len(mean_pred) < 22:
            raise RuntimeError(
                "DeepEnsembleTransitionModel requires a 22-channel physics checkpoint "
                "with explicit privileged observations"
            )
        eta_plating = float(mean_pred[16])
        plating_risk = float(np.clip(mean_pred[14], 0.0, 1.0))

        risks = {
            "life_damage": max(0.0, float(mean_pred[13])),
            "plating_risk": plating_risk,
            "thermal_risk": float(np.clip(mean_pred[15], 0.0, 1.0)),
        }
        uncertainty = {k: float(std_pred[idx]) for idx, k in enumerate(self._state_keys)}

        # Microscopic privileged observations from 22-channel physics supervision
        priv_obs = {
            "eta_plating": float(mean_pred[16]),
            "delta_l_sei": float(max(0.0, mean_pred[17])),
            "cs_surf_ne": float(max(0.0, mean_pred[18])),
            "cs_surf_pe": float(max(0.0, mean_pred[19])),
            "delta_phi_e": float(max(0.0, mean_pred[20])),
            "delta_temp_core_surf": float(max(0.0, mean_pred[21])),
        }

        return TransitionOutput(
            next_state=next_state,
            diagnostics=diagnostics,
            risks=risks,
            uncertainty=uncertainty,
            priv_obs=priv_obs,
        )

    def step_contract(
        self,
        state: LifecycleState,
        action: LifecycleAction,
        context: dict[str, float] | None = None,
    ) -> Any:
        """Step transition model directly using LifecycleState and LifecycleAction dataclasses."""
        action_array = np.asarray(action.to_array(), dtype=float)
        return self.step(state=state.to_dict(), action=action_array, context=context)

    def save_weights(self, path: str | Path) -> None:
        """Serialize ensemble model weights and normalization stats to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save weights from an unfitted ensemble.")
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "num_models": self.num_models,
            "hidden_dim": self.hidden_dim,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim,
            "input_mean": torch.as_tensor(self.input_mean, dtype=torch.float32),
            "input_std": torch.as_tensor(self.input_std, dtype=torch.float32),
            "target_mean": torch.as_tensor(self.target_mean, dtype=torch.float32),
            "target_std": torch.as_tensor(self.target_std, dtype=torch.float32),
            "models": [m.state_dict() for m in self.models],
            "config": self.config,
        }
        torch.save(payload, save_path)

    def load_weights(self, path: str | Path) -> None:
        """Load ensemble model weights and normalization stats from disk."""
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location=self.device)
        self.num_models = int(payload["num_models"])
        self.hidden_dim = int(payload["hidden_dim"])
        self.input_dim = int(payload["input_dim"])
        self.output_dim = int(payload["output_dim"])
        self.input_mean = np.asarray(payload["input_mean"], dtype=float)
        self.input_std = np.asarray(payload["input_std"], dtype=float)
        self.target_mean = np.asarray(payload["target_mean"], dtype=float)
        self.target_std = np.asarray(payload["target_std"], dtype=float)
        checkpoint_config = dict(payload.get("config", {}))
        runtime_config = dict(self.config)
        self.config = checkpoint_config
        self.config.update(runtime_config)

        self.models = [
            SingleMLPModel(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.output_dim).to(self.device)
            for _ in range(self.num_models)
        ]
        for model, state_dict in zip(self.models, payload["models"]):
            model.load_state_dict(state_dict)

        self.is_fitted = True
