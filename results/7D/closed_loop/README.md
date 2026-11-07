# 7D closed-loop status (cell 1)

## What is complete

- **Identification**: adjacent-RPT Q–V, voltage difference, per-cycle capacity, RPT capacity change, adjacent 11D means, and RPT pulse spans/changes; one GP per interval and bounded MCMC.
- **Supported posterior**: physical feature-noise scales; 61.4–67.8% of posterior samples lie inside the completed-candidate simulation support.
- **P2D validation**: Slurm 40854 ran three in-support posterior draws for the full 500 cycles.
  - draw 400 (posterior sample row 400, nearest candidate 55): mean RPT Q–V RMSE **19.0 mV**, max capacity relative error **0.3%** — passes 30 mV / 1%.
  - draws 401/402 complete but capacity errors are 2.6%/3.2% — fail.
- **MSCC baseline**: completed candidate 55 (40614), 500 cycles, RPT Q–V RMSE 18–23 mV, capacity error 0.43%–0.67%.

## What is not complete

- `p2d_closed_loop_validated=false` under the all-draw criterion; only draw 400 is validated.
- The posterior 90% ranges for k_dead, LAM_PE, LAM_NE and k_cr remain wider than one decade. These dimensions are prior-dominated with the released RPT/cycle observations; the one-decade criterion is not met for full 7D.
- No parameter truth exists; this is not a parameter-correctness or mechanism-equivalence claim.

## Evidence

- Identification: `results/7D/interval_identification/pilot_cell1_physnoise/README.md`
- P2D validation: `results/7D/interval_identification/pilot_cell1_physnoise/p2d_validation.json`
- MSCC baseline: `results/7D/mscc_baseline/README.md`
- Forward job: 40854, all three tasks COMPLETED.

## Verdict

The 7D **engineering loop** is closed for a supported posterior draw: identification → support check → full 500-cycle P2D → RPT Q–V/capacity comparison. Full 7D **scientific identification** is not complete because the weak LAM/plating dimensions remain prior-dominated and the all-draw criterion fails.
