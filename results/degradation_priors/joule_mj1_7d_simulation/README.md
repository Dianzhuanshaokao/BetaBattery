# Cell 1 fixed-condition 7D candidate production

## Scope and status

The fixed-condition adapter and bounded candidate producer are experimental. The user independently approved one CPUcompute/c9/4CPU/24h/no-requeue run under call_1e8a1cc68fcc49a58d601f93c6eddd4c: one mode control plus seven seed-7 prior draws, each beginning at the RPT100 draw-942 physical-coordinate anchor. The unique submission is **40196**, execution commit `f36fe87`; the first authorized scheduler query confirmed RUNNING onCPUcompute/c9 with4CPUs. Storage preflight fell back from /data/lab permission denial to `results/degradation_priors/joule_mj1_7d_simulation/40196`; candidate0 completed the20-batch RPT100 conditional tail and entered M cycling. No candidate terminal outcome is yet recorded. See [submission.json](submission.json).

The authority is [joule_mj1_7d_simulation.json](../../../configs/joule_mj1_7d_simulation.json); the producer is [joule_mj1_7d_simulate.py](../../../scripts/joule_mj1_7d_simulate.py). Every candidate may attempt at most 400 M cycles and 172 RPT batches/650 RPT steps; RPT100 has an unmodeled prefix. First candidate failure stops that candidate; remaining fixed IDs may proceed. Global/storage failure stops the job. No retry/refill or reuse of historical budgets.

Outputs are stored by Slurm job ID, with one directory per candidate, a contract snapshot, accepted native state and trajectory artifacts, masked raw capacity/R prediction, original failure diagnostics and terminal records. Native arrays, logs and state files remain outside Git; retain only selected small audit/index files in Git. Source matching, parameter truth, likelihood and training readiness remain false. No training or M501 is authorized.
