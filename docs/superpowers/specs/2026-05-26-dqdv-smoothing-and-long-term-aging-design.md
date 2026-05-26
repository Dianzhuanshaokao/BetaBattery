# Design Spec: dQ/dV Smoothing and Long-Term Aging Configuration

This document specifies the design for implementing dQ/dV moving window smoothing and updating the aging protocol to 50 cycles with 10-cycle RPT checkpoints.

## 1. dQ/dV Moving Window Smoothing

To stabilize Incremental Capacity Analysis (ICA) and reduce numerical noise in the computed `dQ/dV` curves, we introduce centered moving average smoothing.

### Proposed Changes
- In `src/degradation/rpt_features.py`, modify `compute_dqdv_curve` signature to accept `window_size: int = 5`.
- After calculating the gradient of interpolated capacity `q_interp` over the `voltage_grid`, apply a rolling window average using pandas:
  ```python
  dq_dv = np.gradient(q_interp, voltage_grid)
  if window_size > 1:
      dq_dv = pd.Series(dq_dv).rolling(window=window_size, center=True, min_periods=1).mean().to_numpy()
  ica = dq_dv.copy()
  ```

## 2. Long-Term 50-Cycle Testing Configuration

We configure the simulator to run a long-term aging test of 50 cycles, checking in with a Short RPT every 10 cycles.

### Proposed Changes
- In `src/degradation/simulator.py`, update the `ProtocolConfig` defaults:
  ```python
  @dataclass
  class ProtocolConfig:
      period: str = "30 seconds"
      cycles_per_checkpoint: int = 10
      n_checkpoints: int = 5
      # ...
  ```
- The long-term aging steps will follow the MSCC charging protocol:
  1. Discharge at 1C until 2.5V.
  2. Multi-stage CC charging (using MSCC configuration).
  3. CV hold at 4.2V until C/100.
- Checkpoints will occur at cycles 10, 20, 30, 40, and 50, running the default 7-step Short RPT protocol.

## 3. Verification Plan
- Implement unit tests in `tests/test_simulator.py` to verify:
  - Custom `window_size` in `compute_dqdv_curve`.
  - Correct smoothing application (checking that smoothed curve is smoother than raw gradient).
- Run the local pytest suite to ensure no regressions.
- Update `src/calibration/run_batch_simulation.py` to use `cycles_per_checkpoint=10` and `n_checkpoints=5` and verify a sample execution on the cluster.
