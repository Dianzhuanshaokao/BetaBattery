# Global adjacent-RPT posterior with 11D posterior-std noise — cell 1

Inputs: the 95D interval vector (absolute RPT capacities, 10-point Q–V,
20-point per-cycle capacity, interval length, adjacent 11D means, pulse
spans/changes). The adjacent-11D features now use the **actual 11D posterior
standard deviation** at the start/end RPTs instead of a blanket 0.5 scale.

Model: registered 7D log10 triangular prior, one GP per interval feature,
bounded Metropolis, 1,500 steps / 500 burn-in / thin 2, 500 samples, acceptance
29.9%, 71.4% of samples inside the completed-candidate support.

## Posterior 90% ranges

| coordinate | q95−q05 (log10) |
| --- | ---: |
| D_SEI | 0.244 |
| Ω_SEI | 0.152 |
| k_dead | 0.898 |
| k_plating | 0.766 |
| LAM_PE | 5.010 |
| LAM_NE | 4.643 |
| k_cr | 0.871 |

`range_within_one_decade=false`. Using the 11D posterior spread brings k_dead
and k_cr within one decade, but LAM_PE/LAM_NE remain prior-dominated. The
candidate feature sensitivity analysis shows their effect on capacity/Q–V is
far below the available observation/model-discrepancy noise; this is a
data-limited global identifiability result.

## Boundary

- `parameter_truth_available=false`, `verdict_emitted=false`,
  `scientific_acceptance=false`.
- Not used for P2D validation.
- A separate literature order-of-magnitude prior scenario is in
  `../pilot_cell1_lamprior/`; it must not be mixed with this registered-prior run.
