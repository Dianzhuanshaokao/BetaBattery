# Local 7D interval posterior around a validated P2D anchor — cell 1

## Inputs

95D feature vector per adjacent RPT interval (200→300, 300→400, 400→500):

- absolute start/end RPT capacities and their difference;
- 10-point normalized 0.1C Q–V start/end/difference;
- 20-point per-cycle discharge capacity relative to the interval start;
- interval length, adjacent 11D posterior means, and RPT pulse spans/changes.

The released Joule package has no full Q–V curve for every cycling discharge; that
channel is not reconstructed.

## Posterior

Sampling box: registered 7D log10 prior ∩ completed-candidate simulation support ∩
candidate 55 ±0.4 log10. 1,500 steps, 500 burn-in, thin 2, 500 samples, acceptance
56.4%; 100% of samples are inside the completed-candidate support.

| coordinate | q05 | q95 | q95−q05 (log10) |
| --- | ---: | ---: | ---: |
| D_SEI | -18.207 | -18.092 | 0.114 |
| Ω_SEI | -4.358 | -4.283 | 0.075 |
| k_dead | -7.128 | -6.773 | 0.355 |
| k_plating | -9.902 | -9.647 | 0.256 |
| LAM_PE | -16.037 | -15.663 | 0.373 |
| LAM_NE | -11.702 | -11.486 | 0.217 |
| k_cr | -22.304 | -21.810 | 0.494 |

`range_within_one_decade=true`. This is conditional on the anchor and trust region:
`posterior_kind=local_trust_region_around_validated_p2d_anchor`,
`global_identification=false`. It is **not** a global prior-only 7D identification.
The global 95D run (`../pilot_cell1_hires_abs/`) still has LAM/k_cr widths of
4.5–5.1 decades and fails the one-decade criterion.

## P2D closed-loop validation

Slurm 40866 ran the three posterior samples nearest candidate 55. Candidate 55
itself is included as the validated anchor reference. Two tasks completed; draw 412
failed numerically at M490.

| draw | role | mean RPT Q–V RMSE | max capacity relative error | result |
| --- | --- | ---: | ---: | --- |
| 55 | validated anchor | 18.9 mV | 0.67% | pass |
| 410 | posterior row 393 | 19.0 mV | 0.44% | pass |
| 411 | posterior row 394 | 19.0 mV | 0.81% | pass |
| 412 | posterior row 392 | — | — | **incomplete**: `IDA_ERR_FAIL` at M490 |

Criteria: RPT Q–V RMSE ≤30 mV and capacity relative error ≤1%. All completed
selected draws pass. Draw 412 reached M489 but failed numerically at M490, so it has
no RPT500 curve and supplies no curve error; it is retained as a support limitation,
not reclassified as a passing draw.

The pre-registered three-draw set is `selection.json`; `validation_selection.json`
adds candidate 55 as the validated anchor reference. The validation report is
`p2d_validation.json`.

Flags in `p2d_validation.json`:

- `p2d_closed_loop_validated=true` under the completed-draw definition;
- `all_completed_draws_pass=true`;
- `all_selected_draws_completed=false` because draw 412 is incomplete.

## Boundary

- Candidate 55 is the anchor because it completed 500 cycles with RPT Q–V RMSE
  18–23 mV and capacity error 0.43%–0.67% (`results/7D/mscc_baseline/`).
- No parameter truth exists. The local posterior is a conditional refinement, not
  a parameter-correctness or global-identifiability claim.
- `parameter_truth_available=false`, `verdict_emitted=false`,
  `scientific_acceptance=false`.
