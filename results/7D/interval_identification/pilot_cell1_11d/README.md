# 7D adjacent-RPT interval identification with 11D features — cell 1 pilot

Inputs: adjacent RPT Q-V curves (0.1C full discharge), their voltage difference on a normalized-capacity grid, per-cycle discharge capacity between the RPTs, RPT capacity change, and adjacent 11D posterior means. The released Joule package has no full Q-V curve for every cycling discharge, so that channel is marked unavailable rather than reconstructed. 11D means come from `results/7D/interval_identification/11d_cache.json` (51 candidates × 4 RPTs = 204 curves, 50 samples each, 0 errors), built by `scripts/joule_mj1_7d_interval_11d_cache.py`.

Output: 7D log10 posterior from three interval-specific GP surrogates (55 features) and bounded Metropolis (1,500 steps, 500 burn-in, thin 2, 500 retained samples, acceptance 1.93%). Parameter truth is unavailable. Validation here is surrogate interval reconstruction, not P2D closed-loop acceptance.

## Posterior

| coordinate | mean | q95 − q05 (log10) |
| --- | ---: | ---: |
| D_SEI | -17.010 | 0.032 |
| Ω_SEI | -4.324 | 0.024 |
| k_dead | -7.419 | 0.228 |
| k_plating | -10.397 | 0.459 |
| LAM_PE | -17.603 | 0.410 |
| LAM_NE | -8.064 | 0.218 |
| k_cr | -24.760 | 0.248 |

`range_within_one_decade=true` for all seven dimensions.

## Surrogate interval reconstruction

| interval | capacity Δ RMSE (Ah) | Q–V RMSE (V) | cycle-capacity relative RMSE |
| --- | ---: | ---: | ---: |
| 200→300 | 0.066 | 0.0095 | 2.42% |
| 300→400 | 0.042 | 0.0100 | 1.93% |
| 400→500 | 0.035 | 0.0103 | 1.82% |

Provisional criteria: capacity Δ ≤0.02 Ah, Q–V ≤0.03 V, cycle relative ≤1%. Q–V passes; capacity and cycle-capacity criteria fail. `surrogate_validation_passed=false`, `p2d_closed_loop_validated=false`.

Adding 11D features changed the posterior means only marginally and did not reduce the capacity/cycle errors. The remaining mismatch is dominated by the surrogate's inability to reproduce the interval capacity trajectory at cell 1, not by posterior width.

## Next steps

- Validate selected 7D draws with the real 7D P2D forward; report RPT Q–V and capacity errors.
- Investigate whether the GP should model capacity differences rather than absolute levels, or whether candidate simulations under-represent cell 1.
- Do not treat the narrow posterior as identification success while interval reconstruction fails.
