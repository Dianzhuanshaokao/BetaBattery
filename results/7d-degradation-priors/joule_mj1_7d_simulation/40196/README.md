# Conditional Joule MJ1 7D candidate simulation

This directory contains one explicitly approved fixed-condition job. Each candidate starts from the same verified cell-1 RPT100 draw-942 parameter anchor and fixed hidden/reservoir conditions, with a fresh phi-dependent assembly. It does not reuse evolved native state. Candidate failures stop only that candidate; IDs are never retried or replaced. This is forward data production only: source matching, parameter truth, verdicts, likelihood, and training readiness remain false.

Final confirmation record: Slurm COMPLETED/0:0, eight terminal IDs, seven complete trajectories and candidate5 numerical failure; the independent run allowance is used up. See [parent index](../README.md) and [original producer summary](summary.json). States, trajectories and failed diagnostics are retained locally; no posterior training occurred.
