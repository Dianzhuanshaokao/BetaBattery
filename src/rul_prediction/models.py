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
            # return mock std for non-probabilistic models
            return preds, np.zeros_like(preds)
