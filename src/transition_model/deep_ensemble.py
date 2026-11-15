from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from lifecycle.contracts import LIFECYCLE_STATE_KEYS
from transition_model.model import (
    CANONICAL_OUTPUT_DIM,
    LEGACY_22D_KEEP_INDICES,
    LEGACY_22D_SCHEMA_VERSION,
    migrate_legacy_22d_targets,
    prepare_21d_targets,
    unpack_21d_prediction,
)

if TYPE_CHECKING:
    from lifecycle.contracts import LifecycleAction, LifecycleState
    from transition_model.model import TransitionOutput


class SingleMLPModel(nn.Module):
    """Single Multi-Layer Perceptron member within the Deep Ensemble."""

    def __init__(self, input_dim: int = 21, hidden_dim: int = 128, output_dim: int = CANONICAL_OUTPUT_DIM):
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

    _state_keys = list(LIFECYCLE_STATE_KEYS)

    def __init__(
        self,
        num_models: int = 5,
        hidden_dim: int = 128,
        input_dim: int = 21,
        output_dim: int = CANONICAL_OUTPUT_DIM,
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

        states_input, targets = prepare_21d_targets(
            states=states,
            next_states=next_states,
            diagnostics=diagnostics,
            risks=risks,
            priv_obs=priv_obs,
        )

        features = self._extract_features(states_input, actions, contexts)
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
        return unpack_21d_prediction(
            state=state,
            state_vec=state_vec,
            c_rates=c_rates,
            i_cut=i_cut,
            mean_pred=mean_pred[0],
            std_pred=std_pred[0],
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

    def _load_payload(self, path: str | Path) -> dict[str, Any]:
        try:
            return torch.load(path, map_location=self.device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=self.device)

    def _apply_payload_metadata(self, payload: dict[str, Any], *, target_output_dim: int) -> None:
        self.num_models = int(payload["num_models"])
        self.hidden_dim = int(payload["hidden_dim"])
        self.input_dim = int(payload["input_dim"])
        self.output_dim = int(target_output_dim)
        self.input_mean = np.asarray(payload["input_mean"], dtype=float)
        self.input_std = np.asarray(payload["input_std"], dtype=float)
        checkpoint_config = dict(payload.get("config", {}))
        runtime_config = dict(self.config)
        self.config = checkpoint_config
        self.config.update(runtime_config)

    def load_weights(self, path: str | Path) -> None:
        """Load canonical 21-channel ensemble model weights and normalization stats from disk."""
        payload = self._load_payload(path)
        ckpt_dim = int(payload["output_dim"])
        if ckpt_dim == 22:
            raise ValueError(
                "Legacy 22-channel ensemble checkpoint detected; migrate explicitly via "
                f"load_legacy_22d_weights(path, schema_version={LEGACY_22D_SCHEMA_VERSION!r})."
            )
        if ckpt_dim != CANONICAL_OUTPUT_DIM:
            raise ValueError(
                f"Expected {CANONICAL_OUTPUT_DIM}-channel ensemble checkpoint, got output_dim={ckpt_dim}."
            )
        self._apply_payload_metadata(payload, target_output_dim=CANONICAL_OUTPUT_DIM)
        self.target_mean = np.asarray(payload["target_mean"], dtype=float)
        self.target_std = np.asarray(payload["target_std"], dtype=float)

        self.models = [
            SingleMLPModel(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.output_dim).to(self.device)
            for _ in range(self.num_models)
        ]
        for model, state_dict in zip(self.models, payload["models"]):
            model.load_state_dict(state_dict)

        self.is_fitted = True

    def load_legacy_22d_weights(self, path: str | Path, *, schema_version: str) -> None:
        """Explicitly migrate and load a legacy 22-channel ensemble checkpoint into 21D layout."""
        if schema_version != LEGACY_22D_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported legacy schema_version={schema_version!r}; "
                f"expected {LEGACY_22D_SCHEMA_VERSION!r}."
            )
        payload = self._load_payload(path)
        ckpt_dim = int(payload["output_dim"])
        if ckpt_dim != 22:
            raise ValueError(
                f"load_legacy_22d_weights requires output_dim=22, got output_dim={ckpt_dim}."
            )
        keep_idx = list(LEGACY_22D_KEEP_INDICES)
        self._apply_payload_metadata(payload, target_output_dim=CANONICAL_OUTPUT_DIM)
        self.target_mean = np.asarray(payload["target_mean"], dtype=float)[keep_idx]
        self.target_std = np.asarray(payload["target_std"], dtype=float)[keep_idx]

        self.models = [
            SingleMLPModel(input_dim=self.input_dim, hidden_dim=self.hidden_dim, output_dim=self.output_dim).to(self.device)
            for _ in range(self.num_models)
        ]
        keep_tensor = torch.as_tensor(keep_idx, dtype=torch.long, device=self.device)
        for model, raw_state_dict in zip(self.models, payload["models"]):
            migrated_sd = {}
            for key, tensor in raw_state_dict.items():
                if key.endswith(".weight") and tensor.ndim == 2 and tensor.shape[0] == 22:
                    migrated_sd[key] = tensor.index_select(0, keep_tensor)
                elif key.endswith(".bias") and tensor.ndim == 1 and tensor.shape[0] == 22:
                    migrated_sd[key] = tensor.index_select(0, keep_tensor)
                else:
                    migrated_sd[key] = tensor
            model.load_state_dict(migrated_sd)

        self.is_fitted = True
