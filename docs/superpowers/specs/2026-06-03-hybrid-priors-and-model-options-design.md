# Spec: Configurable Hybrid Priors and 5 Coupled Model Options

## 1. Goal
The objective is to refine the Simulation-Based Inference (SBI) active calibration in the `BetaBattery` workspace by:
1.  Enabling configurable prior distributions (both `Uniform` and `TruncatedNormal`) centered around optimized literature sweep parameters.
2.  Aligning the PyBaMM simulation options for the **5 Coupled** degradation model to use lumped thermal physics and sigmoid-smoothed open-circuit potential.

---

## 2. Design Details

### A. Configuration Spec Updates
We update `configs/calibration_spec.json` to define Gaussian prior centers and standard deviations based on the paper's best-fit configurations:
*   `sei_lithium_diffusivity` -> `prior_type`: `"normal"`, `center`: `-18.0`, `std`: `1.0`, `bounds`: `[-22.0, -17.0]`
*   `plating_rate_constant` -> `prior_type`: `"normal"`, `center`: `-10.0`, `std`: `1.0`, `bounds`: `[-12.0, -8.0]`
*   `negative_lam_rate` -> `prior_type`: `"normal"`, `center`: `-8.55`, `std`: `1.0`, `bounds`: `[-12.0, -7.5]`
*   `negative_critical_stress` -> `prior_type`: `"normal"`, `center`: `8.48`, `std`: `0.5`, `bounds`: `[6.0, 9.0]`
*   `positive_lam_rate` -> `prior_type`: `"normal"`, `center`: `-17.53`, `std`: `1.5`, `bounds`: `[-19.0, -4.0]`
*   `positive_critical_stress` -> `prior_type`: `"normal"`, `center`: `8.64`, `std`: `0.5`, `bounds`: `[7.5, 9.5]`

### B. Custom PyTorch Prior Distributions (`sbi_engine.py`)
*   **`TruncatedNormal` class:** Inherits from `torch.distributions.Distribution`. Implements inverse CDF sampling (`rsample` and `sample`) to guarantee samples are generated within bounds, and returns log-probability normalized over the truncated CDF interval.
*   **`HybridPrior` class:** Inherits from `torch.distributions.Distribution`. Combines individual independent dimension-wise distributions (`Uniform` and `TruncatedNormal`) into a single multi-dimensional joint distribution matching the structure expected by the `sbi` library.

### C. Simulation Options (`degradation_config.json`)
Update the simulator model options:
*   `"thermal": "lumped"`
*   `"open-circuit potential": "current sigmoid"`

---

## 3. Scope and Verification Plan
1.  **Unit Testing:** Implement unit tests verifying the correctness of `TruncatedNormal` and `HybridPrior` sampling and `log_prob` bounds.
2.  **Configuration Verification:** Ensure the new options are parsed cleanly and do not crash PyBaMM simulation runs.
3.  **SBI Compatibility Test:** Verify that the normalizing flow density estimator (SNPE) trains successfully using the hybrid prior.
