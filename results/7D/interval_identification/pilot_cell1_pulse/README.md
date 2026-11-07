# Pulse-augmented interval posterior — cell 1

Adds adjacent-RPT pulse-resistance span and mean-change features to the 63D interval vector. Absolute pulse means are excluded because the model/real series-resistance offset would otherwise dominate; only within-RPT spans and start→end changes are used.

- 1,500 steps, 500 burn-in, thin 2, 500 samples, acceptance 62.1%.
- 61.4% of samples are inside the completed-candidate simulation support.
- Surrogate interval validation passes the provisional Q–V/capacity/cycle criteria.
- Posterior 90% ranges remain wider than one decade for k_dead, LAM_PE, LAM_NE and k_cr; `range_within_one_decade=false`.

The pulse features do not resolve the weakly identified LAM/plating dimensions. Full 7D identification remains data-limited; this posterior is descriptive, not a parameter-truth claim.
