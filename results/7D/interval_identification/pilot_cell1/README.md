# 7D adjacent-RPT interval identification — cell 1 pilot

Inputs: adjacent RPT Q-V curves (0.1C full discharge), their voltage difference on a normalized-capacity grid, per-cycle discharge capacity between the RPTs, and RPT capacity change. The released Joule package has no full Q-V curve for every cycling discharge, so that channel is marked unavailable rather than reconstructed. 11D posterior parameters are not yet part of the training features because candidate-level 11D summaries are not stored.

Output: 7D log10 posterior from three interval-specific GP surrogates and bounded Metropolis (2,000 steps, 600 burn-in, thin 2, 700 retained samples, acceptance 1.45%). Parameter truth is unavailable. Validation here is surrogate interval reconstruction, not P2D closed-loop acceptance.

## Posterior

| coordinate | mean | q95 − q05 (log10) |
| --- | ---: | ---: |
| D_SEI | -17.008 | 0.022 |
| Ω_SEI | -4.322 | 0.023 |
| k_dead | -7.456 | 0.221 |
| k_plating | -10.477 | 0.459 |
| LAM_PE | -17.677 | 0.410 |
| LAM_NE | -8.050 | 0.170 |
| k_cr | -24.732 | 0.248 |

`range_within_one_decade=true` for all seven dimensions.

## Surrogate interval reconstruction

| interval | capacity Δ RMSE (Ah) | Q–V RMSE (V) | cycle-capacity relative RMSE |
| --- | ---: | ---: | ---: |
| 200→300 | 0.066 | 0.0095 | 2.42% |
| 300→400 | 0.041 | 0.0100 | 1.92% |
| 400→500 | 0.035 | 0.0103 | 1.81% |

Provisional criteria: capacity Δ ≤0.02 Ah, Q–V ≤0.03 V, cycle relative ≤1%. Q–V passes; capacity and cycle-capacity criteria fail. Therefore `surrogate_validation_passed=false` and `p2d_closed_loop_validated=false`. The posterior range criterion passes, but this pilot is not a scientific acceptance.

## Next steps

- Add 11D posterior means at the two RPT ends as candidate-level features; this requires caching 11D inversions for each candidate RPT curve.
- Validate the selected 7D draws with the real 7D P2D forward and report RPT Q–V and capacity errors.
- Do not treat the narrow posterior as identification success while interval reconstruction error remains above criterion.
