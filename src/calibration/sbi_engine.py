import json
import torch
import numpy as np
from sbi.inference import SNPE_C
from sbi.utils import BoxUniform

class SBICalibrator:
    def __init__(self, spec_path):
        with open(spec_path, "r") as f:
            self.spec = json.load(f)
            
        self.num_params = len(self.spec)
        lows = torch.tensor([s["bounds"][0] for s in self.spec])
        highs = torch.tensor([s["bounds"][1] for s in self.spec])
        self.prior = BoxUniform(low=lows, high=highs)
        
    def simulator_wrapper(self, theta):
        # theta is a tensor of parameters. We mock simulator features for test speed.
        # Feature vector shape: (num_samples, num_features)
        # We output a mock capacity trend matching theta values
        features = []
        for t in theta:
            # mock feature: capacity cycle 0 and cycle 1
            f1 = 5.0 + float(t[0]) * 0.05
            f2 = 4.8 + float(t[1]) * 0.1
            features.append([f1, f2])
        return torch.tensor(features, dtype=torch.float32)
        
    def calibrate(self, x_obs, num_samples=50):
        # Step 1: sample parameters from prior
        theta = self.prior.sample((num_samples,))
        
        # Step 2: run simulations
        x = self.simulator_wrapper(theta)
        
        # Step 3: set up and run SNPE
        inference = SNPE_C(prior=self.prior)
        density_estimator = inference.append_simulations(theta, x).train()
        posterior = inference.build_posterior(density_estimator)
        
        # Step 4: condition on observation and sample
        x_obs_tensor = torch.tensor(x_obs, dtype=torch.float32).unsqueeze(0)
        samples = posterior.sample((100,), x=x_obs_tensor)
        
        # Step 5: Compute mean parameter set
        mean_theta = samples.mean(dim=0).numpy()
        
        calibrated = {}
        for idx, s in enumerate(self.spec):
            calibrated[s["name"]] = float(mean_theta[idx])
            
        return calibrated
