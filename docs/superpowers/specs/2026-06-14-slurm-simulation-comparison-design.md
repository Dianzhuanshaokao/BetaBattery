---
name: slurm-simulation-comparison
description: "Design for running single PyBaMM simulations on Slurm with calibration parameters and comparing them with experimental degradation data (SOH, LLI, LAM_NE, LAM_PE, R, dQ/dV)."
---

# Design: Slurm Simulation & Experimental Data Comparison Script

We need to create a script to run a single PyBaMM degradation simulation on Slurm with custom calibration parameters specified via the command-line interface (CLI). The simulation must follow the protocol in `configs/degradation_config.json` (78 aging cycles followed by a short RPT). Finally, the script must compare the simulation results against experimental/observed data (specifically for cell D of the `Expt5_StandardCycle` experiment) and plot the differences in SOH, LLI, LAM_NE, LAM_PE, R, and dQ/dV.

## 1. System Architecture

We will implement two new files:
1. **Python Script:** `src/calibration/run_single_comparison.py` — handles CLI parsing, simulator execution, data loading, comparison calculations, and plotting.
2. **Slurm Script:** `slurm/run_single_comparison.sbatch` — wrapper to schedule and execute the Python script on node `c9` using the `CPUcompute` partition.

```mermaid
graph TD
    User([User CLI / Slurm Job]) --> SBATCH[slurm/run_single_comparison.sbatch]
    SBATCH --> PyScript[src/calibration/run_single_comparison.py]
    PyScript --> Spec[configs/calibration_spec.json]
    PyScript --> DegConfig[configs/degradation_config.json]
    PyScript --> ExpData[data/LG_M50T/cleaned/25T_1C_Expt5_StandardCycle_cell_D/]
    PyScript --> Solver[PyBaMM Solver]
    Solver --> Plot[results/simulation_comparison.png]
```

## 2. Component Design

### 2.1 CLI Interface (Python)
The script will parse arguments dynamically based on the parameters defined in `configs/calibration_spec.json`.
- CLI arguments will match the parameter `name` field (e.g. `--sei_lithium_diffusivity`).
- Input values are expected in the **transformed scale** (e.g. log10 values like `-20.0` or linear values).
- If a parameter is not specified on the CLI, it will not be overridden, allowing PyBaMM to fall back to its nominal default.
- Other options:
  - `--cell-folder`: Default to `25T_1C_Expt5_StandardCycle_cell_D`.
  - `--output-plot`: Path to save the comparison plot (default: `results/simulation_comparison.png`).
  - `--n-checkpoints`: Number of RPT checkpoints to simulate (default: `15`, to match the experimental summary).

### 2.2 Simulation Protocol Alignment
The script will run the simulation with:
- `ProtocolConfig` set up with:
  - `cycles_per_checkpoint = 78`
  - `n_checkpoints = 15`
  - `rpt_config = "short"`
  - `checkpoint_throughput_targets_ah` and `estimated_throughput_per_ageing_cycle_ah` aligned dynamically based on the experimental cell's capacity and temperature parameters.
- Base configuration loaded from `configs/degradation_config.json`.
- Parameters decoded back to physical scale (e.g. $10^{x}$ if `transform == "log10"`) before applying overrides.

### 2.3 Experimental Data Loading & Feature Comparison
- **Loading:** Load `summary.csv` and `traces.csv` from the experimental cell folder.
- **Metrics:** Compare simulated columns vs experimental columns:
  - **SOH:** `soh_pct` vs simulated `soh_pct`
  - **LLI:** `lli_pct` vs simulated `lli_pct`
  - **LAM_NE:** `lam_ne_pct` vs simulated `lam_ne_pct`
  - **LAM_PE:** `lam_pe_pct` vs simulated `lam_pe_pct`
  - **R:** `dcir_ohm` vs simulated `dcir_ohm` (or calculated `dcir_ohm` / `dcir_middle_ohm`)
  - **dQ/dV:** `compute_dqdv_curve` on the `low_rate_discharge` trace for both experimental and simulation at the final checkpoint.

### 2.4 Plotting Specification
We will plot a 2x3 grid:
- **Subplot [0,0]:** SOH (%) vs Cycle / Throughput (compare simulation line with experimental markers).
- **Subplot [0,1]:** LLI (%) vs Cycle / Throughput.
- **Subplot [0,2]:** Ohmic Resistance R (Ohm) vs Cycle / Throughput.
- **Subplot [1,0]:** LAM_NE (%) vs Cycle / Throughput.
- **Subplot [1,1]:** LAM_PE (%) vs Cycle / Throughput.
- **Subplot [1,2]:** dQ/dV (Ah/V) vs Voltage at the final checkpoint (e.g., CP15).

## 3. Slurm Configuration

The sbatch script `slurm/run_single_comparison.sbatch` will contain:
```bash
#!/bin/bash
#SBATCH --job-name=single-comparison
#SBATCH --partition=CPUcompute
#SBATCH -w c9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/zxsun/BetaBattery/logs/%x-%j.out
#SBATCH --error=/home/zxsun/BetaBattery/logs/%x-%j.err

# Load conda and activate environment
source /home/zxsun/miniconda3/etc/profile.d/conda.sh
conda activate pp

# Change directory and set PYTHONPATH
cd /home/zxsun/BetaBattery
export PYTHONPATH=src

# Run simulation and comparison
python src/calibration/run_single_comparison.py "$@"
```

## 4. Verification Plan

1. **Local Test Run:** Run with a minimal number of checkpoints (e.g. `--n-checkpoints 2`) to verify the simulation runs correctly and the plotting code executes without errors.
2. **Full Run on Slurm:** Submit via `sbatch slurm/run_single_comparison.sbatch --sei_lithium_diffusivity -20.0` and monitor job execution.
3. **Verification of Output:** Confirm `results/simulation_comparison.png` is generated and contains the 6 expected plots with proper titles, labels, legends, and comparison data.
