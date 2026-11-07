# MSCC supported P2D baseline — cell 1

This directory pins a completed, simulated-support 7D candidate for MSCC development. It is not a posterior mean and not a parameter-truth claim.

## Selection

- Candidate: `40614/candidate_55`.
- Criterion: minimum normalized interval-feature RMSE to cell 1 among the 50 completed candidate trajectories (candidate 55 has the lowest: 1.88).
- Status: completed the full 500-cycle P2D trajectory.
- 7D log10: `[-18.041209, -4.333443, -7.162395, -9.502344, -15.867128, -11.302291, -22.155985]`.

## Validation against cell 1 RPTs

| RPT | Q–V RMSE (V) | max |ΔV| (V) | model capacity (Ah) | real capacity (Ah) | capacity relative error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.0226 | 0.0820 | 3.1196 | 3.1388 | 0.61% |
| 300 | 0.0200 | 0.0666 | 3.0772 | 3.0981 | 0.67% |
| 400 | 0.0188 | 0.0565 | 3.0438 | 3.0621 | 0.60% |
| 500 | 0.0180 | 0.0499 | 3.0153 | 3.0282 | 0.43% |

Criteria: RPT Q–V RMSE ≤30 mV and capacity relative error ≤1%. Candidate 55 passes both (mean Q–V 19.9 mV, max capacity error 0.67%) and completed the full trajectory.

## Error-source finding

The failed validation (Slurm 40839) used GP posterior mean/q10/q90 draws. The mean is outside the successful-candidate support in D_SEI, LAM_NE and k_cr; the other draws are also outside. IDAKLU then fails at M cycles or RPT full discharge (`IDA_CONV_FAIL`). The simulator itself completes 500 cycles for supported candidates such as candidate 55. The failure is therefore parameter extrapolation, not a broken forward model.

## Use for MSCC

- Use a completed candidate draw (or a draw explicitly checked against `simulated_support_bounds`) as the MSCC baseline and as the initial condition for control studies.
- Do not use GP posterior mean/q10/q90 draws for P2D runs unless they are inside the simulated support; `scripts/joule_mj1_7d_posterior_forward.py` now refuses unsupported draws.
- Candidate 55 is a stable 500-cycle baseline with small cell-1 RPT errors; it is still a simulation candidate, not a measured truth.
