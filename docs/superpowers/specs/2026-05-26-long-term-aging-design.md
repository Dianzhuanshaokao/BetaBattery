# Design Spec: Long-Term Aging & dQ/dV Curve Smoothing

## Background & Objectives
This document specifies the design for running a 50-cycle long-term aging simulation in `BetaBattery` with RPT checkpoints every 10 cycles, utilizing a Short RPT protocol and a 5-point moving window smoothing for the Incremental Capacity Analysis (ICA / dQ/dV) curves.

## Design Details

### 1. dQ/dV Curve Smoothing (`src/degradation/rpt_features.py`)
The dQ/dV (ICA) calculation will be smoothed using a post-differentiation centered moving average with a window size of 5 points.
- **Function:** `compute_dqdv_curve(trace_df: pd.DataFrame, voltage_points: int = 256, window_size: int = 5) -> CurveFeatures`
- **Implementation:** 
  1. Interpolate capacity values onto a linear voltage grid.
  2. Compute the gradient of capacity with respect to voltage using `np.gradient`.
  3. Smooth the computed gradient values using `pd.Series.rolling` with `window=window_size`, `center=True`, and `min_periods=1`.

### 2. Protocol Configuration (`src/degradation/simulator.py`)
The testing protocol is updated to run 50 aging cycles in total, checking every 10 cycles.
- **Total cycles:** 50
- **Checkpoint interval:** 10 cycles
- **Checkpoints:** 5 checkpoints (at cycles 10, 20, 30, 40, 50)
- **Settings in `ProtocolConfig`:**
  - `cycles_per_checkpoint = 10`
  - `n_checkpoints = 5`
- **Short RPT Steps:**
  1. Rest for 30 minutes.
  2. Discharge at 0.1C until 2.5 V.
  3. Rest for 30 minutes.
  4. Charge at 0.1C until 4.2 V.
  5. Hold at 4.2 V until C/100.
  6. Rest for 10 minutes.
  7. Discharge at 1C for 10 seconds.

### 3. Simulator Updates
Ensure `CoupledDegradationSimulator` handles the updated checkpoints and uses the smoothed dQ/dV curve features.

## Verification & Testing Plan
- **Unit Tests:** Add test cases in `tests/test_simulator.py` and `tests/test_rul.py` (if applicable) verifying that:
  - `compute_dqdv_curve` applies smoothing and works correctly with custom window sizes.
  - `ProtocolConfig` correctly parses the new default cycles (10 cycles per checkpoint, 5 checkpoints).
- **Cluster Run:** Run parallel batch simulations to verify convergence on `c11` cluster node.
