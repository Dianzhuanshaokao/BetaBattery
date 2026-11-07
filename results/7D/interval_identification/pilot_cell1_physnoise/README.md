# Physical-noise interval posterior — cell 1

Inputs: adjacent RPT Q–V, their differences, per-cycle capacity, RPT capacity change, adjacent 11D means. The likelihood now uses physical feature-noise scales (0.01 Ah capacity, 0.03 V Q–V, 0.01 cycle relative, 0.5 log10 11D) instead of 5% of the training spread.

## Posterior

- 1,500 steps, 500 burn-in, thin 2, 500 samples, acceptance 62.9%.
- 67.8% of samples lie inside the completed-candidate simulation support.
- Surrogate interval validation passes the provisional Q–V/capacity/cycle criteria.
- Posterior 90% ranges fail the one-decade criterion for several weakly identified dimensions:

| coordinate | mean | q95−q05 (log10) |
| --- | ---: | ---: |
| D_SEI | -18.499 | 0.972 |
| Ω_SEI | -4.345 | 0.219 |
| k_dead | -6.455 | 1.309 |
| k_plating | -10.029 | 0.925 |
| LAM_PE | -12.260 | 4.510 |
| LAM_NE | -12.499 | 7.670 |
| k_cr | -23.636 | 2.610 |

`range_within_one_decade=false`. The wide LAM/plating ranges are prior-dominated; the physical-noise likelihood no longer forces an unsupported narrow posterior.

## P2D validation

Three in-support samples were selected (rows 400, 12, 1; nearest to candidates 55, 33, 58 in normalized support distance) and submitted as Slurm 40854. Results will be recorded in `p2d_validation.json`.

This is a descriptive posterior, not a parameter-truth or full-7D-identifiability claim.
