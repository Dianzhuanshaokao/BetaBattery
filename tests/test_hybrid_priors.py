import pytest
import torch
from calibration.sbi_engine import TruncatedNormal, HybridPrior

def test_truncated_normal():
    loc = 0.0
    scale = 1.0
    low = -1.0
    high = 1.0
    
    dist = TruncatedNormal(loc, scale, low, high)
    
    # Test sampling
    samples = dist.sample((1000,))
    assert samples.shape == (1000,)
    assert torch.all(samples >= low)
    assert torch.all(samples <= high)
    
    # Test log_prob
    assert isinstance(dist.log_prob(torch.tensor(0.0)), torch.Tensor)
    assert dist.log_prob(torch.tensor(2.0)) == float("-inf")
    assert dist.log_prob(torch.tensor(-2.0)) == float("-inf")

def test_hybrid_prior():
    specs = [
        {"prior_type": "normal", "center": 0.0, "std": 1.0, "bounds": [-1.0, 1.0]},
        {"prior_type": "uniform", "bounds": [5.0, 10.0]}
    ]
    
    prior = HybridPrior(specs)
    
    # Test sample shape
    samples = prior.sample((100,))
    assert samples.shape == (100, 2)
    assert torch.all(samples[:, 0] >= -1.0)
    assert torch.all(samples[:, 0] <= 1.0)
    assert torch.all(samples[:, 1] >= 5.0)
    assert torch.all(samples[:, 1] <= 10.0)
    
    # Test log_prob shape
    log_probs = prior.log_prob(samples)
    assert log_probs.shape == (100,)
