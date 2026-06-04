# Configurable Hybrid Priors and 5 Coupled Model Options Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement configurable hybrid priors (mixing Uniform and Truncated Normal distributions) for SBI calibration, and configure the 5 Coupled model in PyBaMM with lumped thermal properties and current sigmoid OCV smoothing.

**Architecture:** We will define a `TruncatedNormal` and a `HybridPrior` distribution subclassing `torch.distributions.Distribution` in `src/calibration/sbi_engine.py`. These will be instantiated dynamically based on `"prior_type": "normal"` or `"uniform"` settings in `configs/calibration_spec.json`. Finally, we will adjust the solver options in `configs/degradation_config.json`.

**Tech Stack:** Python, PyTorch, SBI, PyBaMM.

---

### Task 1: Update Configuration Spec
Update the calibration specification config to add prior centers, standard deviations, and prior types.

**Files:**
- Modify: `configs/calibration_spec.json`

- [ ] **Step 1: Modify the calibration spec file**
  Overwrite the contents of `configs/calibration_spec.json` with the updated JSON representation including prior centers and standard deviations:
  ```json
  [
    {
      "name": "sei_lithium_diffusivity",
      "kind": "parameter",
      "targets": ["Inner SEI lithium interstitial diffusivity [m2.s-1]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": -18.0,
      "std": 1.0,
      "bounds": [-22.0, -17.0]
    },
    {
      "name": "plating_rate_constant",
      "kind": "parameter",
      "targets": ["Lithium plating kinetic rate constant [m.s-1]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": -10.0,
      "std": 1.0,
      "bounds": [-12.0, -8.0]
    },
    {
      "name": "negative_lam_rate",
      "kind": "parameter",
      "targets": ["Negative electrode LAM constant proportional term [s-1]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": -8.55,
      "std": 1.0,
      "bounds": [-12.0, -7.5]
    },
    {
      "name": "negative_critical_stress",
      "kind": "parameter",
      "targets": ["Negative electrode critical stress [Pa]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": 8.48,
      "std": 0.5,
      "bounds": [6.0, 9.0]
    },
    {
      "name": "positive_lam_rate",
      "kind": "parameter",
      "targets": ["Positive electrode LAM constant proportional term [s-1]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": -17.53,
      "std": 1.5,
      "bounds": [-19.0, -4.0]
    },
    {
      "name": "positive_critical_stress",
      "kind": "parameter",
      "targets": ["Positive electrode critical stress [Pa]"],
      "transform": "log10",
      "prior_type": "normal",
      "center": 8.64,
      "std": 0.5,
      "bounds": [7.5, 9.5]
    }
  ]
  ```

- [ ] **Step 2: Commit**
  ```bash
  git add configs/calibration_spec.json
  git commit -m "config: update calibration specs with normal prior centers"
  ```

---

### Task 2: Create Failing Tests for Custom Distributions
Define a test suite to assert the correctness of sampling and log-probabilities for the `TruncatedNormal` and `HybridPrior` distributions.

**Files:**
- Create: `tests/test_hybrid_priors.py`

- [ ] **Step 1: Write the failing tests**
  Create `tests/test_hybrid_priors.py`:
  ```python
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
      assert dist.log_prob(torch.tensor(0.0)).isinstance(torch.Tensor)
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
  ```

- [ ] **Step 2: Run tests to verify they fail**
  Run: `pytest tests/test_hybrid_priors.py`
  Expected: FAIL with `ImportError: cannot import name 'TruncatedNormal'` or similar.

---

### Task 3: Implement TruncatedNormal and HybridPrior
Implement the classes in `sbi_engine.py` and replace `BoxUniform` instantiation with `HybridPrior`.

**Files:**
- Modify: `src/calibration/sbi_engine.py`

- [ ] **Step 1: Write implementation code**
  Modify `src/calibration/sbi_engine.py` to add `TruncatedNormal` and `HybridPrior` classes, and update `SBICalibrator.__init__` to load the hybrid prior instead of `BoxUniform`.
  
  Add at the beginning of the file (e.g. after lines 7-8):
  ```python
  from torch.distributions import Distribution, Uniform, Normal
  
  class TruncatedNormal(Distribution):
      has_rsample = True
      
      def __init__(self, loc, scale, low, high):
          self.loc = torch.as_tensor(loc, dtype=torch.float32)
          self.scale = torch.as_tensor(scale, dtype=torch.float32)
          self.low = torch.as_tensor(low, dtype=torch.float32)
          self.high = torch.as_tensor(high, dtype=torch.float32)
          self.normal = Normal(self.loc, self.scale)
          
          self.cdf_low = self.normal.cdf(self.low)
          self.cdf_high = self.normal.cdf(self.high)
          self.cdf_diff = torch.clamp(self.cdf_high - self.cdf_low, min=1e-6)
          
          super().__init__(batch_shape=self.loc.shape, event_shape=torch.Size())
          
      def sample(self, sample_shape=torch.Size()):
          with torch.no_grad():
              return self.rsample(sample_shape)
              
      def rsample(self, sample_shape=torch.Size()):
          shape = self._extended_shape(sample_shape)
          u = torch.rand(shape, device=self.loc.device)
          u_scaled = self.cdf_low + u * self.cdf_diff
          u_scaled = torch.clamp(u_scaled, min=1e-7, max=1.0 - 1e-7)
          return self.normal.icdf(u_scaled)
          
      def log_prob(self, value):
          inside = (value >= self.low) & (value <= self.high)
          log_p = self.normal.log_prob(value) - torch.log(self.cdf_diff)
          return torch.where(inside, log_p, torch.full_like(log_p, float("-inf")))
  
  class HybridPrior(Distribution):
      def __init__(self, specs):
          self.specs = specs
          self.dists = []
          lows = []
          highs = []
          for s in specs:
              prior_type = s.get("prior_type", "uniform")
              bounds = s["bounds"]
              lows.append(bounds[0])
              highs.append(bounds[1])
              if prior_type == "normal":
                  self.dists.append(TruncatedNormal(s["center"], s["std"], bounds[0], bounds[1]))
              else:
                  self.dists.append(Uniform(bounds[0], bounds[1]))
                  
          self.low = torch.tensor(lows, dtype=torch.float32)
          self.high = torch.tensor(highs, dtype=torch.float32)
          super().__init__(batch_shape=torch.Size([len(specs)]), event_shape=torch.Size())
          
      def sample(self, sample_shape=torch.Size()):
          samples = [d.sample(sample_shape) for d in self.dists]
          return torch.stack(samples, dim=-1)
          
      def rsample(self, sample_shape=torch.Size()):
          samples = [d.rsample(sample_shape) for d in self.dists]
          return torch.stack(samples, dim=-1)
          
      def log_prob(self, value):
          if value.ndim == 1:
              log_p = torch.stack([d.log_prob(value[i]) for i, d in enumerate(self.dists)])
              return log_p.sum()
          else:
              log_p = torch.stack([d.log_prob(value[:, i]) for i, d in enumerate(self.dists)], dim=-1)
              return log_p.sum(dim=-1)
  ```
  
  And update `SBICalibrator.__init__` around lines 275-283 to use `HybridPrior`:
  ```python
      def __init__(self, spec_path, model_config=None, protocol=None):
          with open(spec_path, "r") as f:
              self.spec = json.load(f)
              
          self.num_params = len(self.spec)
          self.prior = HybridPrior(self.spec)
  ```

- [ ] **Step 2: Run tests to verify they pass**
  Run: `pytest tests/test_hybrid_priors.py`
  Expected: PASS

- [ ] **Step 3: Commit**
  ```bash
  git add src/calibration/sbi_engine.py tests/test_hybrid_priors.py
  git commit -m "feat: implement HybridPrior and TruncatedNormal distributions for SBI"
  ```

---

### Task 4: Configure PyBaMM degradation settings
Update `configs/degradation_config.json` with the options for the 5 Coupled model.

**Files:**
- Modify: `configs/degradation_config.json`

- [ ] **Step 1: Modify the degradation config file**
  Modify `configs/degradation_config.json` to have:
  ```json
  {
    "model_type": "DFN",
    "parameter_set": "OKane2023",
    "options": {
      "SEI": "interstitial-diffusion limited",
      "SEI on cracks": "true",
      "lithium plating": "partially reversible",
      "lithium plating porosity change": "true",
      "particle mechanics": "swelling and cracking",
      "loss of active material": "stress-driven",
      "contact resistance": "true",
      "open-circuit potential": "current sigmoid",
      "SEI film resistance": "distributed",
      "SEI porosity change": "true",
      "thermal": "lumped"
    },
    "parameter_updates": {
      "Ambient temperature [K]": 298.15,
      "Initial temperature [K]": 298.15,
      "Nominal cell capacity [A.h]": 5.0
    }
  }
  ```

- [ ] **Step 2: Run the full SBI calibration test to verify configuration and calibration run**
  Run: `pytest tests/test_sbi.py`
  Expected: PASS

- [ ] **Step 3: Commit**
  ```bash
  git add configs/degradation_config.json
  git commit -m "config: update 5 Coupled model options to use lumped thermal and current sigmoid OCV"
  ```
