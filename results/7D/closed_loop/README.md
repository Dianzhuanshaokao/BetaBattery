# 7D closed-loop status (cell 1)

## Scope

Two distinct results are reported; they must not be mixed.

1. **Registered broad prior, global run**: the data cannot identify LAM_PE/LAM_NE.
2. **Literature order-of-magnitude prior scenario, global run**: all 7D 90%
   ranges are ≤0.736 decade and 3/3 P2D draws pass. This is a prior-conditional
   result, not a data-only global identification.
3. **Local trust-region anchor run**: conditional on candidate 55, with two
   complete posterior draws passing and one solver-incomplete draw.

## Identification

- Inputs: adjacent-RPT 0.1C Q–V (200→300, 300→400, 400→500), their voltage
  difference, per-cycle discharge capacity, absolute RPT capacities, RPT capacity
  change, adjacent 11D posterior means, and RPT pulse spans/changes (95D).
  Adjacent-11D features use the actual 11D posterior standard deviation as noise.
- Registered-prior global run `pilot_cell1_11dnoise`: 90% widths
  0.244/0.152/0.898/0.766/5.010/4.643/0.871 log10 for D_SEI, Ω_SEI, k_dead,
  k_plating, LAM_PE, LAM_NE, k_cr. `range_within_one_decade=false`; LAM is
  prior-dominated.
- Literature prior scenario `pilot_cell1_lamprior`: k_dead, LAM_PE, LAM_NE,
  k_cr use triangular priors on Table-3 mode ±0.5 decade. 90% widths
  0.374/0.184/0.582/0.736/0.442/0.553/0.285; `range_within_one_decade=true`.
  `prior_scenario=lam_kcr_mode_plus_minus_0.5_decade`.
- Local run `pilot_cell1_local55`: candidate 55 ±0.4 log10, 90% widths all
  ≤0.494; `global_identification=false`.

## P2D validation

| run | draws | Q–V RMSE | max capacity error | result |
| --- | --- | ---: | ---: | --- |
| `pilot_cell1_lamprior` | 420/421/422 | 19.0 mV | 0.47%/0.50%/0.59% | 3/3 pass |
| `pilot_cell1_local55` | 55/410/411 | 18.9–19.0 mV | 0.67%/0.44%/0.81% | pass |
| `pilot_cell1_local55` | 412 | — | — | `IDA_ERR_FAIL` at M490 |

For the literature-prior run, `p2d_closed_loop_validated=true`,
`all_completed_draws_pass=true`, `all_selected_draws_completed=true`.
For the local run, the same completed-draw criterion passes but
`all_selected_draws_completed=false`.

## Evidence

- Registered-prior global: `results/7D/interval_identification/pilot_cell1_11dnoise/`
- Literature-prior global: `results/7D/interval_identification/pilot_cell1_lamprior/`
- Local anchor: `results/7D/interval_identification/pilot_cell1_local55/`
- MSCC baseline: `results/7D/mscc_baseline/`

## Boundary

- The literature-prior run is **prior-limited**: the registered-prior run shows
  the data cannot constrain LAM/k_cr to one decade. It is a declared prior
  scenario, not a data-only global identification.
- `parameter_truth_available=false`, `verdict_emitted=false`,
  `scientific_acceptance=false`.
- Candidate 55 is the local anchor because it completed 500 cycles with RPT Q–V
  RMSE 18–23 mV and capacity error 0.43%–0.67%.
