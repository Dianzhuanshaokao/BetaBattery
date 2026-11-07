# Literature order-of-magnitude prior scenario — cell 1

This is a **separate prior scenario**, not the registered broad prior run. The
registered prior remains unchanged in `pilot_cell1_11dnoise/`; this run was made
to test whether an order-of-magnitude prior around the Li et al. (2025) Table-3
modes can close the global 7D range criterion.

## Prior scenario

- Inputs and GP/MCMC: same 95D features and 11D posterior-std noise as
  `../pilot_cell1_11dnoise/`.
- Narrowed dimensions: k_dead, LAM_PE, LAM_NE, k_cr use triangular priors on
  `[mode − 0.5, mode + 0.5]` log10 instead of the registered LHS-scan bounds.
  Modes are the Table-3 best fits already registered in
  `configs/internal/joule_mj1_7d_prior_margins.json`.
- Other dimensions keep the registered prior.
- 1,500 steps, 500 burn-in, thin 2, 500 samples, acceptance 38.2%, support
  fraction 33.6%.

## Posterior 90% ranges

| coordinate | q95−q05 (log10) |
| --- | ---: |
| D_SEI | 0.374 |
| Ω_SEI | 0.184 |
| k_dead | 0.582 |
| k_plating | 0.736 |
| LAM_PE | 0.442 |
| LAM_NE | 0.553 |
| k_cr | 0.285 |

`range_within_one_decade=true` under this prior scenario. The LAM ranges are
**prior-limited**: the registered-prior run shows the data cannot constrain them.
This is not a data-only global identification.

## P2D validation

Slurm 40881 ran three in-support samples nearest the posterior mean for the
full 500 cycles. All three tasks COMPLETED.

| draw | sample row | mean RPT Q–V RMSE | max capacity relative error | result |
| --- | ---: | ---: | ---: | --- |
| 420 | 372 | 19.0 mV | 0.47% | pass |
| 421 | 132 | 19.0 mV | 0.50% | pass |
| 422 | 94 | 19.0 mV | 0.59% | pass |

`p2d_validation.json`: `p2d_closed_loop_validated=true`,
`all_completed_draws_pass=true`, `all_selected_draws_completed=true`.

## Boundary

- `parameter_truth_available=false`, `verdict_emitted=false`,
  `scientific_acceptance=false`.
- Must be reported with `prior_scenario=lam_kcr_mode_plus_minus_0.5_decade`.
- The LAM/k_cr/k_dead ranges are prior-limited. Under the registered broad
  prior, LAM_PE/LAM_NE remain unidentifiable (`../pilot_cell1_11dnoise/`). This
  run is not a data-only global identification.
