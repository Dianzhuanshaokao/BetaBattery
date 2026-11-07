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

## P2D forward validation (Slurm 40839)

Three selected draws were run through the real 7D forward (CPUcompute, 3-task array). All three failed to complete:

| draw | selection | final status | completed RPTs | partial Q–V RMSE | max capacity relative error |
| --- | --- | --- | --- | ---: | ---: |
| 400 | posterior mean | stopped_at_m_cycle_failure | 200, 300 | 25.4 mV | 12.7% |
| 401 | plating q10 | node failure after RPT400 | 200, 300, 400 | 25.0 mV | 15.9% |
| 402 | plating q90 | stopped_at_rpt_failure (RPT300 IDA_CONV_FAIL) | 200 | 26.4 mV | 8.7% |

Partial RPT Q–V errors are 24–27 mV; capacity is 8.7%–15.9% low. No draw completed the full 500 cycles, so `p2d_closed_loop_validated=false`. This is a stronger failure than the surrogate interval check: the identified posterior draws are not feasible full P2D trajectories.

## Next steps

- Diagnose why the identified mean/q10/q90 draws fail P2D integration and underpredict capacity; do not tune the posterior to hide it.
- Investigate whether the GP capacity model or the candidate simulation set is systematically biased low for cell 1.
- Only after a complete P2D draw with acceptable Q–V/capacity error should the identification be considered validated.
