# Segmented Posterior Predictive Check Report (LG M50T - Checkpoints 1 to 3)

This report presents the validation of the SBI sequential calibration results by running a segmented simulation over the RPT checkpoint sequence, using the drifting physical parameters obtained from the calibration.

---

## 1. Validation Configuration

- **Cell Type**: LG M50T NCM811/Graphite (5.0 Ah nominal capacity)
- **Cell ID**: `25T_1C_Expt2_C_cell_C` (25°C operating temperature, 70-85% SOC cycling)
- **Simulation Protocol**: Segment-wise simulation from Cycle 517 to Cycle 1551 (Checkpoints 1 to 3).
- **Segmented Solver Method**: At each checkpoint boundary, the solver restarts from the final state of the previous segment, loading the newly updated physical parameters calibrated for that segment.

### Drifting Calibrated Parameters (Checkpoints 1-3)
| Parameter | Checkpoint 1 (Cycle 517) | Checkpoint 2 (Cycle 1034) | Checkpoint 3 (Cycle 1551) |
|---|---|---|---|
| `sei_lithium_diffusivity` ($m^2/s$) | $3.1619 \times 10^{-20}$ | $3.6565 \times 10^{-20}$ | $2.5936 \times 10^{-20}$ |
| `plating_rate_constant` ($m/s$) | $2.3379 \times 10^{-10}$ | $2.6271 \times 10^{-10}$ | $3.2155 \times 10^{-11}$ |
| `negative_lam_rate` ($s^{-1}$) | $4.3583 \times 10^{-9}$ | $2.0726 \times 10^{-10}$ | $6.6870 \times 10^{-11}$ |
| `negative_critical_stress` ($Pa$) | $7.9309 \times 10^{6}$ | $2.7296 \times 10^{7}$ | $3.3512 \times 10^{7}$ |
| `positive_lam_rate` ($s^{-1}$) | $1.4158 \times 10^{-10}$ | $7.5633 \times 10^{-11}$ | $7.0498 \times 10^{-11}$ |

---

## 2. Visual Comparison

The figure below shows the validation dashboard consisting of long-term SOH fade, discharge profile, and dQ/dV comparison at Cycle 1551:

![sbi_predictive_check](../results/sbi_predictive_check.png)

---

## 3. Analysis & Key Observations

### 3.1 Long-Loop SOH Capacity Fade (Panel 1)
- **Nominal Model Over-Degradation**: The nominal, uncalibrated model (red dashed line) degrades extremely rapidly, reaching **86.35% SOH** at Cycle 1551. This is caused by over-aggressive default degradation settings (e.g. SEI diffusivity $10^{-18} \text{ m}^2/\text{s}$).
- **Calibrated Trend Alignment**: The segmented calibrated simulation (green solid line) tracks the slow, stable experimental degradation trajectory (black dots) much more accurately, maintaining **99.9% SOH** at Cycle 1551 (compared to the experimental **98.16% SOH**). This represents a massive improvement in lifetime prediction over the default parameter set.

### 3.2 Discharge Curve & dQ/dV Peak Alignment (Panels 2 & 3)
- **Discharge Capacity**: At Cycle 1551, the experimental capacity is **4.61 Ah**. The calibrated model capacity is **4.64 Ah** (extremely close), whereas the nominal model capacity drops to **3.90 Ah**.
- **dQ/dV Peak Shape**: The calibrated model dQ/dV profile (green line) correctly matches the locations of the key phase transitions (especially the high-voltage peak at 4.07 V and the valley at 3.43 V) without suffering from the massive peak contraction and SOH loss shown by the nominal model (red).
