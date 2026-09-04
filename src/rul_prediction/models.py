from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
from sklearn.ensemble import RandomForestRegressor
import numpy as np


class RULPredictor:
    def __init__(self, model_type="gpr"):
        self.model_type = model_type
        if model_type == "gpr":
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=0.1)
            self.model = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5)
        else:
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        if self.model_type == "gpr":
            mean, std = self.model.predict(X, return_std=True)
            return mean, std
        else:
            preds = self.model.predict(X)
            return preds, np.zeros_like(preds)


class ActionConditionedRULPredictor:
    """RULrepeat head: predicts remaining life for repeated action protocol."""

    def __init__(self, n_estimators: int = 300, random_state: int = 42):
        self.mean_model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            min_samples_leaf=2,
        )
        self.uncertainty_model = RandomForestRegressor(
            n_estimators=max(100, n_estimators // 2),
            random_state=random_state + 1,
            min_samples_leaf=2,
        )
        self._fitted = False

    def fit(self, state_features: np.ndarray, action_features: np.ndarray, y_rulrepeat: np.ndarray):
        X = self._join_features(state_features, action_features)
        y = np.asarray(y_rulrepeat, dtype=float)
        self.mean_model.fit(X, y)

        train_pred = self.mean_model.predict(X)
        residual = np.abs(y - train_pred)
        self.uncertainty_model.fit(X, residual)
        self._fitted = True

    def predict(self, state_features: np.ndarray, action_features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("ActionConditionedRULPredictor must be fitted before predict().")
        X = self._join_features(state_features, action_features)
        mean = self.mean_model.predict(X)
        std = np.maximum(self.uncertainty_model.predict(X), 1e-6)
        return mean, std

    @staticmethod
    def _join_features(state_features: np.ndarray, action_features: np.ndarray) -> np.ndarray:
        state = np.asarray(state_features, dtype=float)
        action = np.asarray(action_features, dtype=float)

        if state.ndim == 1:
            state = state.reshape(1, -1)
        if action.ndim == 1:
            action = action.reshape(1, -1)
        if state.shape[0] != action.shape[0]:
            raise ValueError("state_features and action_features must share row count")
        return np.concatenate([state, action], axis=1)
