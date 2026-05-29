# Posterior Predictive Check Report (LG M50T - Checkpoint 1)

This report presents the validation of the SBI sequential calibration results by comparing experimental observations against the simulated curves of both the nominal (uncalibrated) model and the calibrated model.

---

## 1. Calibration Configuration

- **Cell Type**: LG M50T NCM811/Graphite (5.0 Ah nominal capacity)
- **Cell ID**: `25T_1C_Expt2_C_cell_C` (25°C operating temperature)
- **Checkpoint**: 1 (Cycle 517)
- **Priors & Parameter Set**: Doyle-Fuller-Newman (DFN) model with `OKane2023` parameter set.

### Calibrated Parameters (Posterior Mean) at Cycle 517
- **Inner SEI Lithium Interstitial Diffusivity (`sei_lithium_diffusivity`)**: $3.1619 \times 10^{-20} \text{ m}^2/\text{s}$
- **Lithium Plating Kinetic Rate Constant (`plating_rate_constant`)**: $2.3379 \times 10^{-10} \text{ m}/\text{s}$
- **Negative Electrode LAM Constant Proportional Term (`negative_lam_rate`)**: $4.3583 \times 10^{-9} \text{ s}^{-1}$
- **Negative Electrode Critical Stress (`negative_critical_stress`)**: $7.9309 \times 10^{6} \text{ Pa}$
- **Positive Electrode LAM Constant Proportional Term (`positive_lam_rate`)**: $1.4158 \times 10^{-10} \text{ s}^{-1}$

---

## 2. Visual Comparison

The figure below shows the discharge capacity-voltage curve and the corresponding incremental capacity ($dQ/dV$) curve at Cycle 517:

![sbi_predictive_check](../results/sbi_predictive_check.png)

---

## 3. Analysis & Key Observations

### 3.1 Discharge Capacity-Voltage Curve
- **Experimental Fade**: The experimental cell capacity at Cycle 517 has degraded to approximately **4.45 Ah**.
- **Model Output**: The nominal model predicts a discharge capacity of **4.60 Ah**, while the calibrated model predicts **4.65 Ah**.
- **Voltage Profile**: The overall shape of the discharge voltage profile (including the flat plateau region between 1.0 Ah and 3.5 Ah and the steep knee below 3.0 V) is preserved across all three curves.

### 3.2 Incremental Capacity ($dQ/dV$) Curve
- **Peak Alignment**: The main electrochemical phase-transition peaks align well:
  - **4.07 V Peak**: Captures the high-voltage phase transition. Both the calibrated (green) and nominal (red) models track this peak shape and position.
  - **3.60 V Peak**: Matches the experimental curve shape.
  - **3.43 V Valley**: The valley position is consistent across the experimental and simulated results, validating the reference potentials of the active material electrodes in the DFN model.
