from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lifecycle.contracts import LIFECYCLE_STATE_KEYS, P2D_STATE_KEYS

if TYPE_CHECKING:
    from lifecycle.contracts import LifecycleAction, LifecycleState


CANONICAL_OUTPUT_DIM = 21
LEGACY_22D_SCHEMA_VERSION = "legacy_22d_v1"
LEGACY_22D_KEEP_INDICES: tuple[int, ...] = (*range(9), *range(10, 22))


def migrate_legacy_22d_targets(targets: np.ndarray, *, schema_version: str) -> np.ndarray:
    """Drop deprecated channel 9 (delta uncertainty_score) from legacy 22D targets."""
    if schema_version != LEGACY_22D_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported legacy target schema_version={schema_version!r}; "
            f"expected {LEGACY_22D_SCHEMA_VERSION!r}."
        )
    arr = np.asarray(targets)
    if arr.ndim != 2 or arr.shape[1] != 22:
        raise ValueError(f"Expected 2D array with 22 target columns, got shape {arr.shape}")
    return arr[:, LEGACY_22D_KEEP_INDICES]


def prepare_21d_targets(
    states: np.ndarray,
    next_states: np.ndarray,
    diagnostics: np.ndarray,
    risks: np.ndarray,
    priv_obs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized 10D input state matrix and canonical 21D regression targets."""
    if priv_obs is None or np.asarray(priv_obs).ndim != 2 or np.asarray(priv_obs).shape[1] != 6:
        raise ValueError("Transition training requires six privileged physics targets")
    states_arr = np.asarray(states, dtype=np.float64)
    next_states_arr = np.asarray(next_states, dtype=np.float64)
    if states_arr.shape[1] not in (9, 10) or next_states_arr.shape[1] not in (9, 10):
        raise ValueError(
            f"Expected 9 or 10 state columns, got states={states_arr.shape}, next_states={next_states_arr.shape}"
        )
    state_deltas = next_states_arr[:, :9] - states_arr[:, :9]
    states_input = (
        np.column_stack([states_arr, np.zeros(len(states_arr), dtype=np.float64)])
        if states_arr.shape[1] == 9
        else states_arr
    )
    targets = np.concatenate(
        [
            state_deltas,
            np.asarray(diagnostics, dtype=np.float64),
            np.asarray(risks, dtype=np.float64),
            np.asarray(priv_obs, dtype=np.float64),
        ],
        axis=1,
    )
    return states_input, targets


def unpack_21d_prediction(
    state: dict[str, float],
    state_vec: np.ndarray,
    c_rates: np.ndarray,
    i_cut: float,
    mean_pred: np.ndarray,
    std_pred: np.ndarray,
) -> TransitionOutput:
    """Decode canonical 21D mean/std predictions into a physically constrained TransitionOutput."""
    n_out = len(mean_pred)
    if n_out == 22:
        raise ValueError(
            "Legacy 22-channel transition output detected; use explicit versioned migration "
            f"(schema_version={LEGACY_22D_SCHEMA_VERSION!r})."
        )
    if n_out != CANONICAL_OUTPUT_DIM:
        raise RuntimeError(
            f"Transition model checkpoint must expose {CANONICAL_OUTPUT_DIM} physics targets, got {n_out}"
        )

    flat_state = np.asarray(state_vec, dtype=float).reshape(-1)
    next_p2d = flat_state[:9] + np.asarray(mean_pred[:9], dtype=float)
    next_p2d[0] = min(float(state.get("soh", flat_state[0])), max(0.0, float(next_p2d[0])))
    next_p2d[1] = max(float(state.get("resistance_ohm", flat_state[1])), float(next_p2d[1]))
    next_p2d[2] = max(273.15, float(next_p2d[2]))
    next_p2d[3] = max(0.0, float(state.get("throughput_ah", flat_state[3])), float(next_p2d[3]))
    for idx, key in ((4, "lli_pct"), (5, "lam_ne_pct"), (6, "lam_pe_pct")):
        next_p2d[idx] = max(0.0, float(state.get(key, flat_state[idx])), float(next_p2d[idx]))

    std_9 = np.maximum(np.asarray(std_pred[:9], dtype=float), 0.0)
    next_state = {key: float(next_p2d[idx]) for idx, key in enumerate(P2D_STATE_KEYS)}
    next_state["uncertainty_score"] = float(np.sqrt(np.mean(std_9 * std_9)))

    diagnostics = {
        "charging_time": max(0.1, float(mean_pred[9])),
        "temperature_k": max(273.15, float(mean_pred[10])),
        "t_max_k": max(273.15, float(mean_pred[10])),
        "voltage_proxy_v": float(np.clip(mean_pred[11], 2.5, 4.35)),
        "avg_c_rate": float(np.mean(c_rates)),
        "i_cut_a": float(i_cut),
    }
    risks = {
        "life_damage": max(0.0, float(mean_pred[12])),
        "plating_risk": float(np.clip(mean_pred[13], 0.0, 1.0)),
        "thermal_risk": float(np.clip(mean_pred[14], 0.0, 1.0)),
    }
    uncertainty = {key: float(std_9[idx]) for idx, key in enumerate(P2D_STATE_KEYS)}
    priv_obs = {
        "negative_electrode_potential_v": float(mean_pred[15]),
        "delta_l_sei": float(max(0.0, mean_pred[16])),
        "cs_surf_ne": float(max(0.0, mean_pred[17])),
        "cs_surf_pe": float(max(0.0, mean_pred[18])),
        "delta_phi_e": float(max(0.0, mean_pred[19])),
        "delta_temp_core_surf": float(max(0.0, mean_pred[20])),
    }
    return TransitionOutput(
        next_state=next_state,
        diagnostics=diagnostics,
        risks=risks,
        uncertainty=uncertainty,
        priv_obs=priv_obs,
    )


@dataclass
class TransitionOutput:
    """Output from an action-conditioned state transition step.
    
    Adheres to AlphaLIB MVP Section 3.2:
    [b_t, a_t, context] -> [b_(t+1), time, energy_loss, T_max, plating_risk, damage, uncertainty, priv_obs]
    """
    next_state: dict[str, float]
    diagnostics: dict[str, float]
    risks: dict[str, float]
    uncertainty: dict[str, float]
    priv_obs: dict[str, float] | None = None


class ProbabilisticTransitionModel:
    """Probabilistic action-conditioned transition model approximating P2D cell dynamics.
    
    In the AlphaLIB MVP architecture (Section 3.2), this model approximates the
    decision-relevant outputs of the P2D digital twin under a complete MSCC+CV charging
    action a_t = [C1, C2, C3, C4], with a fixed 0.15 A CV cutoff.
    
    Supports two backends:
    - 'analytical': Retained only as a fail-closed backend name; unfitted use raises.
    - 'surrogate': Data-driven regression model trained on Stage B P2D simulation datasets.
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

    def __init__(self, config: dict):
        self.config = dict(config)
        self.backend = str(self.config.get("backend", "analytical")).lower()
        self.intervals = np.asarray(self.config.get("soc_intervals", [0.2, 0.2, 0.2, 0.2]), dtype=float)
        if self.intervals.shape != (4,):
            raise ValueError("ProbabilisticTransitionModel requires exactly four SOC intervals")
        self.time_coeff = float(self.config.get("time_coeff", 1.0))
        self.temp_coeff = float(self.config.get("temp_coeff", 12.0))
        self.soh_coeff = float(self.config.get("soh_coeff", 8e-5))
        self.resistance_coeff = float(self.config.get("resistance_coeff", 1e-5))
        self.plating_coeff = float(self.config.get("plating_coeff", 0.03))
        self.base_uncertainty = dict(self.config.get("base_uncertainty", {}))

        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None
        self.residual_std: np.ndarray | None = None
        self.is_fitted = False
        self.ensemble = None

        if self.backend == "deep_ensemble":
            from transition_model.deep_ensemble import DeepEnsembleTransitionModel
            self.ensemble = DeepEnsembleTransitionModel(
                num_models=int(self.config.get("num_models", 5)),
                hidden_dim=int(self.config.get("hidden_dim", 128)),
                config=self.config,
                weights_path=self.config.get("weights_path"),
            )
            self.is_fitted = self.ensemble.is_fitted
        elif "weights_path" in self.config and self.config["weights_path"]:
            self.load_weights(self.config["weights_path"])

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
            raise ValueError(f"Transition model requires exactly 4 action values, got {actions.shape[1]}")
        if contexts is None:
            contexts = np.full((states.shape[0], 1), 298.15, dtype=float)
        contexts = np.asarray(contexts, dtype=float)
        if contexts.ndim == 1:
            contexts = contexts.reshape(-1, 1)
        if contexts.shape != (states.shape[0], 1):
            raise ValueError(f"Transition model requires contexts shape (N, 1), got {contexts.shape}")

        c_rates = actions
        avg_c = np.mean(c_rates, axis=1, keepdims=True)
        avg_c_sq = np.mean(c_rates**2, axis=1, keepdims=True)
        c_sq = c_rates**2

        return np.concatenate([states, c_rates, c_sq, avg_c, avg_c_sq, contexts], axis=1)

    def fit(self, data_or_states: dict[str, np.ndarray] | np.ndarray, *args, **kwargs) -> float:
        """Fit surrogate model on transition dataset arrays.
        
        Supports ridge regression ('surrogate') and neural ensemble ('deep_ensemble').
        """
        if self.backend == "deep_ensemble":
            if not hasattr(self, "ensemble") or self.ensemble is None:
                from transition_model.deep_ensemble import DeepEnsembleTransitionModel
                self.ensemble = DeepEnsembleTransitionModel(
                    num_models=int(self.config.get("num_models", 5)),
                    hidden_dim=int(self.config.get("hidden_dim", 128)),
                    config=self.config,
                )
            loss = self.ensemble.fit(data_or_states, *args, **kwargs)
            self.is_fitted = True
            return loss

        reg_lambda = float(kwargs.get("reg_lambda", 1e-3))
        priv_obs = None
        if isinstance(data_or_states, dict):
            states = data_or_states["states"]
            actions = data_or_states["actions"]
            next_states = data_or_states["next_states"]
            diagnostics = data_or_states["diagnostics"]
            risks = data_or_states["risks"]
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

        X = self._extract_features(states_input, actions, contexts)
        n_samples, n_features = X.shape

        # Closed-form Ridge regression: W = (X^T X + lambda I)^(-1) X^T (Y - mean_Y)
        X_mean = np.mean(X, axis=0)
        Y_mean = np.mean(targets, axis=0)
        X_centered = X - X_mean
        Y_centered = targets - Y_mean

        reg_matrix = reg_lambda * np.eye(n_features)
        self.weights = np.linalg.solve(X_centered.T @ X_centered + reg_matrix, X_centered.T @ Y_centered)
        self.bias = Y_mean - X_mean @ self.weights

        # Compute empirical residual standard deviation for uncertainty estimation
        residuals = targets - (X @ self.weights + self.bias)
        self.residual_std = np.std(residuals, axis=0)
        self.is_fitted = True
        return float(np.mean(residuals**2))

    def save_weights(self, path: str | Path) -> None:
        """Save surrogate model parameters to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save weights from an unfitted model.")
        if self.backend == "deep_ensemble" and self.ensemble is not None:
            self.ensemble.save_weights(path)
            return

        if self.weights is None or self.bias is None:
            raise RuntimeError("Cannot save weights from an unfitted model.")
        np.savez_compressed(path, weights=self.weights, bias=self.bias, residual_std=self.residual_std)

    def load_weights(self, path: str | Path) -> None:
        """Load surrogate model parameters from disk."""
        str_path = str(path)
        if (
            self.backend == "deep_ensemble"
            or "ensemble" in str_path.lower()
            or str_path.endswith(".pt")
            or str_path.endswith(".pth")
        ):
            from transition_model.deep_ensemble import DeepEnsembleTransitionModel
            if not hasattr(self, "ensemble") or self.ensemble is None:
                self.ensemble = DeepEnsembleTransitionModel(config=self.config)
            self.ensemble.load_weights(path)
            self.is_fitted = True
            self.backend = "deep_ensemble"
            return

        data = np.load(path)
        weights = np.asarray(data["weights"], dtype=float)
        bias = np.asarray(data["bias"], dtype=float)
        residual_std = np.asarray(data["residual_std"], dtype=float)
        if weights.ndim != 2 or weights.shape[1] == 22:
            raise ValueError(
                "Legacy 22-channel surrogate checkpoint detected; migrate explicitly via "
                f"load_legacy_22d_weights(path, schema_version={LEGACY_22D_SCHEMA_VERSION!r})."
            )
        if weights.shape[1] != CANONICAL_OUTPUT_DIM or bias.shape != (CANONICAL_OUTPUT_DIM,):
            raise ValueError(
                f"Expected {CANONICAL_OUTPUT_DIM}-channel surrogate checkpoint, "
                f"got weights={weights.shape}, bias={bias.shape}."
            )
        self.weights = weights
        self.bias = bias
        self.residual_std = residual_std
        self.is_fitted = True
        self.backend = "surrogate"

    def load_legacy_22d_weights(self, path: str | Path, *, schema_version: str) -> None:
        """Explicitly migrate and load a legacy 22-channel surrogate/ensemble checkpoint."""
        if schema_version != LEGACY_22D_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported legacy schema_version={schema_version!r}; "
                f"expected {LEGACY_22D_SCHEMA_VERSION!r}."
            )
        str_path = str(path)
        if (
            self.backend == "deep_ensemble"
            or "ensemble" in str_path.lower()
            or str_path.endswith(".pt")
            or str_path.endswith(".pth")
        ):
            from transition_model.deep_ensemble import DeepEnsembleTransitionModel

            if not hasattr(self, "ensemble") or self.ensemble is None:
                self.ensemble = DeepEnsembleTransitionModel(config=self.config)
            self.ensemble.load_legacy_22d_weights(path, schema_version=schema_version)
            self.is_fitted = True
            self.backend = "deep_ensemble"
            return

        data = np.load(path)
        weights = np.asarray(data["weights"], dtype=float)
        bias = np.asarray(data["bias"], dtype=float)
        residual_std = np.asarray(data["residual_std"], dtype=float)
        if weights.ndim != 2 or weights.shape[1] != 22:
            raise ValueError(
                f"load_legacy_22d_weights requires a 22-channel checkpoint, got weights shape {weights.shape}."
            )
        keep = list(LEGACY_22D_KEEP_INDICES)
        self.weights = weights[:, keep]
        self.bias = bias[keep]
        self.residual_std = residual_std[keep]
        self.is_fitted = True
        self.backend = "surrogate"

    def step(self, state: dict[str, float], action: np.ndarray, context: dict[str, float] | None = None) -> TransitionOutput:
        context = context or {}
        dim = len(self.intervals)
        c_rates = np.asarray(action, dtype=float)
        i_cut = float(self.config.get("i_cut_fixed_a", 0.15))

        # 0. If deep ensemble backend is active and fitted, delegate to ensemble
        if self.backend == "deep_ensemble" and hasattr(self, "ensemble") and self.ensemble is not None and self.ensemble.is_fitted:
            return self.ensemble.step(state=state, action=action, context=context)

        # 1. If surrogate backend is active and fitted, use learned model with residual state increment
        if self.backend == "surrogate" and self.is_fitted and self.weights is not None and self.bias is not None:
            state_vec = np.array([float(state.get(k, 0.0)) for k in LIFECYCLE_STATE_KEYS], dtype=float)
            context_vec = np.asarray(
                [[float(context.get("ambient_temperature_k", state.get("temperature_k", 298.15)))]],
                dtype=float,
            )
            feat = self._extract_features(state_vec, action, context_vec)
            if feat.shape[1] != self.weights.shape[0]:
                raise RuntimeError(
                    "Transition checkpoint feature dimension is incompatible with the required "
                    "ambient-temperature context; retrain the surrogate on contexts [N,1]"
                )
            pred = (feat @ self.weights + self.bias).flatten()
            std_pred = (
                np.asarray(self.residual_std, dtype=float)
                if self.residual_std is not None
                else np.full(len(pred), 0.01, dtype=float)
            )
            return unpack_21d_prediction(
                state=state,
                state_vec=state_vec,
                c_rates=c_rates,
                i_cut=i_cut,
                mean_pred=pred,
                std_pred=std_pred,
            )

        # 2. Analytical empirical fallback has been completely removed from AlphaLIB
        raise RuntimeError(
            "Analytical empirical fallback has been completely removed from AlphaLIB. "
            "ProbabilisticTransitionModel requires a fitted data-driven surrogate or DeepEnsemble "
            "trained on real P2D simulation data. Please fit the model or load pre-trained weights."
        )

    def step_contract(
        self,
        state: LifecycleState,
        action: LifecycleAction,
        context: dict[str, float] | None = None,
    ) -> TransitionOutput:
        """Step transition model directly using LifecycleState and LifecycleAction dataclasses."""
        action_array = np.asarray(action.to_array(), dtype=float)
        return self.step(state=state.to_dict(), action=action_array, context=context)
