# BetaBattery: Physics-Based Battery Degradation Simulation & SBI Calibration

BetaBattery is a physics-based battery degradation simulation and parameter calibration platform. It integrates PyBaMM's Doyle-Fuller-Newman (DFN) electrochemical model with Simulation-Based Inference (SBI) to calibrate degradation parameters directly from experimental aging data (Reference Performance Tests).

---

## 📂 Project Structure

```
BetaBattery/
├── configs/
│   └── calibration_spec.json     # Configuration file defining the parameters to calibrate
├── data/
│   ├── CALCE/                    # Cleaned and 30s-resampled CALCE experimental traces
│   │   ├── SP1_25C_LC_OCV_11_5_2015.csv
│   │   ├── SP1_Initial_capacity_10_16_2015.csv
│   │   ├── SP2_25C_DST_50SOC.csv
│   │   ├── SP2_25C_DST_80SOC.csv
│   │   ├── SP2_25C_FUDS_50SOC.csv
│   │   ├── SP2_25C_FUDS_80SOC.csv
│   │   ├── SP2_25C_US06_50SOC.csv
│   │   ├── SP2_25C_US06_80SOC.csv
│   │   └── SP2_Initial_capacity_10_16_2015.csv
│   ├── special_conditions.md     # Catalog of special operating conditions (FC, DST, HPPC)
│   ├── experimental_summary_sample.csv
│   ├── experimental_traces_sample.csv
│   ├── SP1_25C_LC_OCV_11_5_2015.zip  # Samsung INR18650-20R Low Current OCV data
│   ├── SP1_Initial%20capacity_10_16_2015.zip  # Samsung INR18650-20R SP1 Initial Capacity data
│   ├── SP2_25C_DST.zip           # Samsung INR18650-20R DST Profile data
│   ├── SP2_25C_FUDS.zip          # Samsung INR18650-20R FUDS Profile data
│   └── SP2_Initial_capacity_10_16_2015.zip  # Samsung INR18650-20R SP2 Initial Capacity data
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
└── tests/                        # PyTest suite for verifying simulator mechanics
```

---

## 🚀 Getting Started

### 1. Run Parallel Batch Simulation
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

### 2. Run Static SBI Calibration
To calibrate the 5 core physical parameters against a static snapshot of experimental data:
```bash
sbatch slurm/run_sbi_calibration.sbatch
```

### 3. Run Sequential RPT Checkpoint Calibration
To trace physical parameter drift over aging cycles, run the sequential RPT calibration pipeline:
```bash
sbatch slurm/run_sequential_calibration.sbatch
```
This iterates checkpoint-by-checkpoint (re-running calibration every time a new RPT is added) and outputs:
- `results/parameter_aging_trajectory.json`: The sequence of estimated parameter vectors $\{\theta_1, \theta_2, \dots, \theta_K\}$ over cycle numbers.
- `results/parameter_drift_curves.png`: Time-series plots of each parameter showing their drift under historical cycling.

---

## 📈 Current Project Progress

- [x] **Samsung INR18650-20R Datasets**: Downloaded, unzipped, and cleaned the CALCE experimental datasets (low-current OCV, DST, FUDS, US06, and initial capacity profiles), downsampling to a 30s record interval and exporting project-aligned traces under `data/CALCE/`.
- [x] **Core Simulator Refactoring**: Integrated charge-first protocols and set initial SOC to 0.0. Added extraction mapping for RPT step indices.
- [x] **Dynamic Termination**: Implemented SOH-based early stopping (terminating immediately if SOH < 90%) to save compute resources.
- [x] **5-Parameter Specs**: Configured the 5 key physical parameters (`sei_solvent_diffusivity`, `plating_rate_constant`, `negative_lam_rate`, `negative_critical_stress`, `positive_lam_rate`) in the calibration spec.
- [x] **Merged Parallel Pipeline**: Combined simulation runs and figure plotting into `run_batch_simulation.py` to prevent redundant simulation loops, reducing batch simulation runtimes on 10 nodes to under 3 minutes.
- [x] **Standardized Data Schema**: Established a directory layout convention under `data/` for organizing experiments by `{Temperature}T_{DischargeRate}C` and `{Temperature}T_{SpecialConditionAbbreviation}`.

---

## 📋 Future To-Dos & Next Steps

1. **Populate Experimental Data**:
   - Organize and copy real experimental aging datasets into the `data/` folder following the `{Temperature}T_{Rate}C` folder structure.
   
2. **Multi-Condition Simulator Adaptation**:
   - Extend `CoupledDegradationSimulator` to run nested loops across multiple temperatures and discharge rates matching the experimental directories.
   
3. **Calibrate on Real Multi-Temperature Data**:
   - Run `run_sbi_calibration.sbatch` against the real structured experimental dataset to calibrate temperature-dependent parameters (activation energies).
   
4. **Validation (Posterior Predictive Check)**:
   - Run `plot_predictive_check.py` on the calibrated output parameters to verify that the model correctly reproduces the experimental capacity fade and peak shifts.
