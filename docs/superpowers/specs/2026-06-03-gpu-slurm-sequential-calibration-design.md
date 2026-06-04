# Spec: Slurm GPU sequential calibration configuration

## 1. Goal
Modify the sequential calibration Slurm script `slurm/run_sequential_calibration.sbatch` to:
1.  Run on the `c1` node in the `GPUcompute` partition.
2.  Allocate 1 GPU resource (`--gres=gpu:1`).
3.  Load the GCC (`gnu9`) and CUDA (`cuda/11.5`) modules prior to model execution.

---

## 2. Design Details

### A. Slurm Header Updates
Update parameters in `slurm/run_sequential_calibration.sbatch`:
*   `--partition=GPUcompute`
*   `-w c1`
*   Add `#SBATCH --gres=gpu:1`

### B. Module Loading
Add environment setup commands before executing the Python calibration wrapper:
```bash
module load gnu9
module load cuda/11.5
```

---

## 3. Scope and Verification Plan
1.  **Job Submission:** Submit the sbatch script using `sbatch`.
2.  **Job Monitoring:** Check the Slurm queue and verify that the job starts running on `c1` successfully.
3.  **Logs Verification:** Monitor the output log (`logs/beta-sequential-calibration-<job-id>.out`) to ensure no module-loading errors occur and that the sequential calibration starts executing.
