# Invalid diagnostic: hard simulated-support box

This run applied a hard per-coordinate min/max box from the successful candidates. The posterior collapsed onto the box boundary (all seven q95−q05 widths are 0.0; mean equals a corner), because the data likelihood pushes outside the box and the clipped/reflected proposal has nowhere else to go. `surrogate_validation_passed=false`.

This is not a valid posterior and is not used for MSCC. The hard box was removed; identification now reports `simulated_support_sample_fraction` without constraining the sampler. Use `../mscc_baseline/` for the supported P2D baseline.
