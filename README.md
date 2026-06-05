# BetaBattery: Physics-Based Battery Degradation Simulation & SBI Calibration

BetaBattery is a physics-based battery degradation simulation and parameter calibration platform. It integrates PyBaMM's Doyle-Fuller-Newman (DFN) electrochemical model with Simulation-Based Inference (SBI) to calibrate degradation parameters directly from experimental aging data (Reference Performance Tests).

---

## 📂 Project Structure

```
BetaBattery/
├── configs/
│   ├── calibration_spec.json     # Configuration file defining the parameters to calibrate
│   └── degradation_config.json   # Simulation config (model options, parameter set)
├── data/
│   ├── CALCE/                    # Cleaned and 30s-resampled CALCE experimental traces
│   ├── LG_M50T/                  # Raw LG M50T experimental datasets (10°C, 25°C, 40°C)
│   ├── {temp}T_1C_{expt}_{cell}/ # Preprocessed & aligned experimental traces for calibration
│   │   ├── summary.csv           # SOH and DCIR logs for each checkpoint
│   │   └── traces.csv            # Downsampled OCV discharge curves
│   └── special_conditions.md     # Catalog of special operating conditions (FC, DST, HPPC)
├── results/                      # Simulation output figures and parameter json files
├── slurm/
│   ├── run_batch_simulation.sbatch  # SLURM script for parallel batch simulation
│   └── run_sbi_calibration.sbatch    # SLURM script for SBI calibration
├── src/
│   ├── calibration/
│   │   ├── run_batch_simulation.py  # Parallel simulation runner and plotting tool
│   │   ├── run_sbi_calibration.py    # Main script to run SBI calibration on experimental data
│   │   ├── sbi_engine.py             # Normalizing flows and SNPE calibration engine
│   │   └── plot_predictive_check.py  # Validation utility comparing calibrated vs nominal curves
│   └── degradation/
│   │   ├── simulator.py              # DFN simulator with customized degradation physics
│   │   └── rpt_features.py           # Feature extractors (SOH, dQ/dV peaks, DCIR)
│   └── tests/                        # PyTest suite for verifying simulator mechanics
├── download_lg_m50.py            # Zenodo downloader script using aria2c
├── process_lg_m50.py             # Data cleaning, resampling, and formatting script for LG M50T
└── pyproject.toml                # Project configurations and dependencies
```

---

## 🚀 Getting Started

### 1. Activate the Conda Environment
This project uses the `pp` virtual environment created with Conda. Activate it before running local scripts or submitting Slurm jobs:
```bash
conda activate pp
```

The Slurm scripts also activate this environment before launching the calibration or simulation commands.

### 2. Run Parallel Batch Simulation
To verify the simulator with a set of 10 random parameter configurations, submit the batch simulation script to the SLURM cluster:
```bash
sbatch slurm/run_batch_simulation.sbatch
```
This runs the simulation of 10 configurations in parallel. Each simulation:
- Starts from a fully discharged state (**SOC = 0.0**).
- Follows a charge-first protocol.
- Dynamically terminates if the state of health (SOH) drops below **90.0%**.
- Automatically generates three output plots under `results/`:
  - `discharge_curves.png` (Capacity-Voltage curves at checkpoints)
  - `dqdv_curves.png` (Incremental capacity analysis curves)
  - `rpt_degradation_metrics.png` (Cycle-by-cycle LAM_NE, LAM_PE, LLI, and DCIR)

### 3. Run Static SBI Calibration
To calibrate the core physical degradation parameters against a static snapshot of experimental data:
```bash
sbatch slurm/run_sbi_calibration.sbatch
```

### 4. Run Sequential RPT Checkpoint Calibration
To trace physical parameter drift over aging cycles, run the sequential RPT calibration pipeline:
```bash
sbatch slurm/run_sequential_calibration.sbatch
```
This iterates checkpoint-by-checkpoint (re-running calibration every time a new RPT is added) and outputs:
- `results/parameter_aging_trajectory.json`: The sequence of estimated parameter vectors $\{\theta_1, \theta_2, \dots, \theta_K\}$ over cycle numbers.
- `results/parameter_drift_curves.png`: Time-series plots of each parameter showing their drift under historical cycling.

*Note: This pipeline supports **automatic checkpoint-level resume**. If the Slurm job is cancelled or interrupted, resubmitting the job will automatically detect the completed checkpoints from the JSON trajectory file and continue calibrating from where it left off. To force a clean start from checkpoint 1, pass the `--force-fresh` flag.*

---

## 📈 Current Project Progress
- [x] **Auto-Resume and Atomic Iteration Saving**: Added automatic checkpoint-level recovery (`--force-fresh` override) and atomic `.tmp` file replacement with parameter drift plot updates at the end of every calibration iteration to protect against job hangs or cancellations.
- [x] **Physical Protocol Alignment**: Resolved solver non-convergence by adjusting the constant voltage (CV) charge step transition from a current-based cutoff to a time-based duration cutoff, ensuring physical smoothness.
- [x] **Solver Timeout and Step limits**: Refactored the simulation subprocess to enforce a maximum step limit of 2000 and a subprocess-level timeout. Configured the timeout to scale dynamically (`max(checkpoints) * 600.0` seconds) to avoid premature termination during multi-cycle runs.
- [x] **Samsung INR18650-20R Datasets**: Downloaded and unzipped the CALCE experimental datasets (low-current OCV, DST, FUDS, US06, and initial capacity profiles), downsampling to a 30s record interval and exporting project-aligned traces under `data/CALCE/`.
- [x] **LG M50T NCM811/Graphite Dataset**: Automated downloading (~48 GB across all 5 experiments) via high-speed `aria2c` multi-threaded API from Zenodo.
- [x] **Automated Preprocessing Script (`process_lg_m50.py`)**: Traverses experimental directories, cleans and aligns 0.1C OCV discharge traces, resamples timeseries to 30s intervals, interpolates missing DCIR values, and creates standard `{temp}T_1C_{expt}_{cell}/` folders. Resolves casing directory differences (e.g. Cell A vs cell A).
- [x] **LG M50T Data Processing Completion**: Successfully processed all 5 experiments, compiling 40 experimental cells into standard cleaned schema directories.
- [x] **Multi-Temperature Calibration Support**: Modified `run_sequential_calibration.py` to auto-detect nominal cell capacity (5.0 Ah for LG M50T vs 2.0 Ah for Samsung 20R) and handle folders with multiple underscores, enabling selective cell calibration via `--folders` flag.
- [x] **Core Simulator Refactoring**: Integrated charge-first protocols and set initial SOC to 0.0. Added extraction mapping for RPT step indices.
- [x] **Dynamic Termination**: Implemented SOH-based early stopping (terminating immediately if SOH < 90%) to save compute resources.
- [x] **6-Parameter Specs**: Configured the key physical parameters (`sei_lithium_diffusivity`, `plating_rate_constant`, `negative_lam_rate`, `negative_critical_stress`, `positive_lam_rate`, `positive_critical_stress`) in the calibration spec.
- [x] **Standard-Cycle Cracking Stability**: Reduced the negative electrode cracking rate factor to keep Expt5 standard-cycle simulations from hitting the particle crack-length limit around cycle 99.
- [x] **SBI Early-Termination Robustness**: Penalized incomplete simulations with boundary feature values instead of dropping them, allowing the density estimator to learn away from non-convergent parameter regions.
- [x] **Merged Parallel Pipeline**: Combined simulation runs and figure plotting into `run_batch_simulation.py` to prevent redundant simulation loops, reducing batch simulation runtimes on 10 nodes to under 3 minutes.
- [x] **Standardized Data Schema**: Established a directory layout convention under `data/` for organizing experiments by `{Temperature}T_{DischargeRate}C` and `{Temperature}T_{SpecialConditionAbbreviation}`.

---

## 📋 Future To-Dos & Next Steps

1. **Monitor Active Sequential Calibration**:
   - Track progress of active Slurm job **31598** on node `c1` for `25T_1C_Expt5_StandardCycle_cell_D`. Ensure it completes checkpoints 2 and 3 and updates `parameter_aging_trajectory.json`.
   
2. **Sequential Multi-Temperature Calibration Validation**:
   - Run sequential calibration on other cells (e.g. `--folders 10T_1C_Expt2_C_cell_A,40T_1C_Expt2_C_cell_E`) to extract physical parameter degradation trajectories under different ambient temperatures.
   
3. **Posterior Predictive Check**:
   - Run `plot_predictive_check.py` on the calibrated output parameters to verify that the model correctly reproduces the experimental capacity fade and peak shifts.
