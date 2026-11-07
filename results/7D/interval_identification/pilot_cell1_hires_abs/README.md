# Global adjacent-RPT interval posterior — cell 1

Inputs: 95D feature vector per adjacent RPT interval (200→300, 300→400, 400→500):
absolute start/end RPT capacities, 10-point normalized Q–V start/end/difference,
20-point per-cycle discharge capacity relative to the interval start, interval length,
adjacent 11D posterior means, and RPT pulse spans/changes. The released Joule package
has no full Q–V curve for every cycling discharge; that channel is not reconstructed.

Model: one GP per interval feature (constant×Matérn2.5+white), bounded Metropolis on
the registered 7D log10 triangular prior, physical feature-noise scales. 1,500 steps,
500 burn-in, thin 2, 500 samples, acceptance 30.9%.

## Posterior 90% ranges

| coordinate | q95−q05 (log10) |
| --- | ---: |
| D_SEI | 0.304 |
| Ω_SEI | 0.161 |
| k_dead | 1.082 |
| k_plating | 0.667 |
| LAM_PE | 5.112 |
| LAM_NE | 4.454 |
| k_cr | 1.530 |

`range_within_one_decade=false`. Absolute RPT capacities and denser Q–V/cycle features
reduce the widths relative to the 63D pilot, but LAM_PE, LAM_NE, k_cr and k_dead remain
prior-dominated on the released cell-1 observations. This is a data-limited global
identifiability result; it is not a tuning failure and not a parameter-truth claim.

## Boundary

- `parameter_truth_available=false`, `verdict_emitted=false`, `scientific_acceptance=false`.
- This global posterior is not used for the closed-loop P2D validation.
- The local trust-region result is in `../pilot_cell1_local55/`.
