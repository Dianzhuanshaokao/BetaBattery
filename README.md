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
│   ├── Oxford_Kokam/             # Oxford Kokam SLPB533459H4 740 mAh ageing dataset
│   ├── {temp}T_1C_{expt}_{cell}/ # Preprocessed & aligned experimental traces for calibration
│   │   ├── summary.csv           # SOH and DCIR logs for each checkpoint
│   │   └── traces.csv            # Downsampled OCV discharge curves
│   └── special_conditions.md     # Catalog of special operating conditions (FC, DST, HPPC)
├── results/                      # Simulation output figures and parameter json files
├── slurm/
│   ├── run_batch_simulation.sbatch      # SLURM script for parallel batch simulation
│   └── run_surrogate_calibration.sbatch # SLURM script for multi-node surrogate calibration
├── src/
│   ├── calibration/
│   │   ├── run_batch_simulation.py  # Parallel simulation runner and plotting tool
│   │   ├── run_sbi_calibration.py    # Main script to run SBI calibration on experimental data
│   │   ├── sbi_engine.py             # Normalizing flows and SNPE calibration engine
│   │   └── plot_predictive_check.py  # Validation utility comparing each cumulative SBI config
│   └── degradation/
│   │   ├── simulator.py              # DFN simulator with customized degradation physics
│   │   └── rpt_features.py           # Feature extractors (SOH, dQ/dV peaks, DCIR)
│   └── tests/                        # PyTest suite for verifying simulator mechanics
├── download_lg_m50.py            # Zenodo downloader script using aria2c
├── process_lg_m50.py             # Data cleaning, resampling, and formatting script for LG M50T
├── download_oxford_kokam.py      # ORA downloader for Oxford Kokam ageing data
├── process_oxford_kokam.py       # Data cleaning script for Oxford Kokam pseudo-OCV traces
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

### 3. Run Surrogate Calibration on GPU Nodes
To sample simulator outputs across GPU nodes, train the forward surrogate, invert parameters, and run validation:
```bash
sbatch slurm/run_surrogate_calibration.sbatch
```
The Slurm script runs sample generation across `c1`, `c2`, and `c3`, writes logs under `logs/`, and stores all surrogate artifacts under `results/surrogate_calibration/`.

### 4. Run Sequential RPT Checkpoint Calibration
To calibrate degradation parameters with an expanding RPT observation window, run the sequential RPT calibration pipeline:
```bash
python src/calibration/run_sequential_calibration.py --folders "25T_1C_Expt5_StandardCycle_cell_D" --max-checkpoints 3
```
This project uses a **cumulative calibration** interpretation. Checkpoint 0 is an explicit calibration iteration: CP0 uses only the observed CP0 initial-state data to estimate $\theta_0$, CP1 uses observed CP0..CP1 to estimate $\theta_1$, and so on through CP`k`, which uses observed CP0..CP`k`. For every iteration, the simulator starts from the same checkpoint-0 initial state and runs to the experimental cumulative throughput target for the current checkpoint. The resulting $\theta_k$ is therefore the best-fit parameter vector for the accumulated evidence up to checkpoint `k`, not a segment-only parameter to be stitched after $\theta_{k-1}$.

Checkpoint alignment is based on **throughput capacity**, not cycle number, because cycle count is only a nominal schedule index while aging dose is controlled by cumulative throughput. The calibration scripts first look for a total-throughput column in `summary.csv` such as `throughput_ah`, `cumulative_throughput_ah`, `Throughput Capacity [A h]`, or `Cumulative Throughput [A h]`. If separate cumulative charge and discharge throughput columns are present, they are summed. LG summary files expose `Charge Throughput [A h]`; in this project that field is treated as the dataset-provided cumulative throughput coordinate for checkpoint alignment. If no throughput column is available, the pipeline falls back to protocol-based throughput estimates from the cycle count and nominal capacity.

`Cycle Number` is still retained in summaries and parameter trajectory metadata because it identifies the experimental RPT schedule and is useful for cross-checking against source files. It should not be used as the primary calibration progress variable when throughput data exists, and predictive check plots use throughput capacity as the checkpoint x-axis when that column is available.

`Throughput Capacity` means cumulative absolute capacity passed through the cell in ampere-hours. It accumulates both charge and discharge capacity, and RPT diagnostic capacity is part of the accumulated dose. In PyBaMM it is computed by integrating absolute current over time, `dQ_throughput/dt = |I| / 3600`, so charge, discharge, and diagnostic pulses all add positive aging dose.

For LG M50T Experiment 5, one aging set consists of 78 repeated aging cycles followed by an RPT. The aging cycle is constant-current/constant-voltage 1C charge, a 30 minute rest, 0.3C discharge, and another 30 minute rest. The source experiment uses both long RPT and short RPT procedures, alternating after odd/even aging sets according to the source schedule.

Long and short RPT definitions are stored outside the simulator in `configs/rpt_long.json` and `configs/rpt_short.json`. `configs/degradation_config.json` selects the default RPT config through `experiment_protocol_notes.Expt5_StandardCycle.rpt_schedule.default_rpt_config`; changing that field to `configs/rpt_long.json`, `configs/rpt_short.json`, or another compatible JSON file switches the RPT protocol without editing source code. Aging steps are recorded every 30 seconds. RPT steps use the `period` specified in the selected RPT config, so the short PUL RPT can use its 10 second pulse resolution while long RPT can keep the dataset-matched coarser period.

The number of aging cycles simulated for each checkpoint is derived from the experimental throughput targets and the protocol's estimated total throughput per aging cycle. The simulated summary records both `throughput_ah` and `target_throughput_ah` so the alignment error can be inspected.

SOH is interpreted relative to the beginning-of-life checkpoint 0 baseline. Experimental `soh_pct` values are used as BOL-relative values directly and are not renormalized to CP1.

The primary SBI refinement loss uses directly observable RPT features: SOH and DCIR/PUL resistance. For pulse-based diagnostics, the scalar `dcir_ohm` feature is extracted from the middle pulse pair of the selected RPT: the middle PUL pulse for short PUL RPT or the middle GITT pulse pair for long RPT. The simulator also records `dcir_mean_ohm` for pulse trains as a diagnostic, but the main scalar resistance feature is the middle-pulse value. `LLI`, `LAM_NE`, and `LAM_PE` are retained as model diagnostic outputs and plotting fields, but PyBaMM internal degradation variables are not used as hard supervision in the main SBI loss.

The Oxford Kokam dataset is stored under `data/Oxford_Kokam/` and can be refreshed with `python download_oxford_kokam.py` followed by `python process_oxford_kokam.py`. It contains 8 Kokam SLPB533459H4 740 mAh pouch cells aged at 40°C with characterisation every 100 drive cycles. The cleaner exports each cell under `data/Oxford_Kokam/cleaned/40T_DriveCycle_Oxford_Kokam_cell_{n}/` using the same `summary.csv` and `traces.csv` schema as LG M50T. The public Oxford file provides 1C and pseudo-OCV characterisation curves but no pulse-resistance measurement, so `dcir_ohm` is currently a 0.015 Ohm placeholder to preserve the calibration input contract. `lli_pct`, `lam_ne_pct`, and `lam_pe_pct` are estimated from `OCVdc` by fitting graphite/positive-electrode OCP windows from the Marquis2019 parameter set, and the output includes `ocv_fit_rmse_v` plus `ocv_fit_voltage_offset_v` diagnostics. These OCV-derived degradation modes should be treated as inferred priors, not direct experimental labels.

The literature-optimized model hyperparameters tracked by the project are: Inner SEI lithium interstitial diffusivity, Inner or outer SEI partial molar volume, SEI growth activation energy, Dead lithium decay constant, Lithium plating kinetic rate constant, Positive electrode LAM constant proportional term, Negative electrode LAM constant proportional term, Negative electrode cracking rate, and Negative electrode diffusivity activation energy. In PyBaMM the negative electrode cracking-rate law is represented as a function; `configs/calibration_spec.json` uses `Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]` as the scalar calibration proxy. The active SBI prior is uniform over the configured initial bounds, so initial simulation sampling is not biased by a Gaussian center/std. The bounds are engineering search ranges around the local `OKane2023` defaults and should be narrowed after posterior checks identify stable, identifiable regions.

This pipeline outputs:
- `results/parameter_aging_trajectory.json`: The sequence of cumulative best-fit parameter vectors $\{\theta_0, \theta_1, \dots, \theta_K\}$ over checkpoint throughput targets.
- `results/parameter_drift_curves.png`: Time-series plots showing how the cumulative best-fit parameter estimates change as more RPT checkpoints are included.

For posterior predictive checks under this cumulative interpretation, validate each calibrated config by rerunning from checkpoint 0 to the final check checkpoint. For example, a CP3 check plot compares $\theta_0$, $\theta_1$, $\theta_2$, and $\theta_3$ after each config is simulated through the CP3 throughput target. When experimental throughput is available, the check plot uses throughput capacity as the checkpoint x-axis. The check plot intentionally omits nominal/uncalibrated curves so the comparison focuses on how cumulative SBI evidence changes the calibrated model configuration.

*Note: This pipeline supports **automatic checkpoint-level resume**. If the Slurm job is cancelled or interrupted, resubmitting the job will automatically detect the completed checkpoints from the JSON trajectory file and continue calibrating from where it left off. To force a clean start from checkpoint 0, pass the `--force-fresh` flag.*

### 5. Train a Forward Surrogate before Parameter Inversion
Before direct parameter identification, the project can train a neural forward surrogate from random simulator samples:
```bash
python src/calibration/run_surrogate_calibration.py \
  --folders "25T_1C_Expt5_StandardCycle_cell_D" \
  --max-checkpoints 3 \
  --simulations 200 \
  --jobs 8
```
This workflow first samples parameter vectors from the configured uniform bounds, runs PyBaMM forward simulations, filters failed samples, and trains a neural network to predict RPT features from model parameters. After the forward network is trained, it is frozen and optimized inversely against the real RPT features to predict a parameter vector. The predicted vector is then validated once with a real PyBaMM run and the validation status is written under `results/surrogate_calibration/`.

---

## 📈 Current Project Progress
- [x] **Auto-Resume and Atomic Iteration Saving**: Added automatic checkpoint-level recovery (`--force-fresh` override) and atomic `.tmp` file replacement with parameter drift plot updates at the end of every calibration iteration to protect against job hangs or cancellations.
- [x] **Physical Protocol Alignment**: Resolved solver non-convergence by adjusting the constant voltage (CV) charge step transition from a current-based cutoff to a time-based duration cutoff, ensuring physical smoothness.
- [x] **Solver Timeout and Step limits**: Refactored the simulation subprocess to enforce a maximum step limit of 2000 and a subprocess-level timeout. Configured the timeout to scale dynamically (`max(checkpoints) * 600.0` seconds) to avoid premature termination during multi-cycle runs.
- [x] **Samsung INR18650-20R Datasets**: Downloaded and unzipped the CALCE experimental datasets (low-current OCV, DST, FUDS, US06, and initial capacity profiles), downsampling to a 30s record interval and exporting project-aligned traces under `data/CALCE/`.
- [x] **LG M50T NCM811/Graphite Dataset**: Automated downloading (~48 GB across all 5 experiments) via high-speed `aria2c` multi-threaded API from Zenodo.
- [x] **Automated Preprocessing Script (`process_lg_m50.py`)**: Traverses experimental directories, cleans and aligns 0.1C OCV discharge traces, resamples timeseries to 30s intervals, interpolates missing DCIR values, and creates standard `{temp}T_1C_{expt}_{cell}/` folders. Resolves casing directory differences (e.g. Cell A vs cell A).
- [x] **LG M50T Data Processing Completion**: Successfully processed all 5 experiments, compiling 40 experimental cells into standard cleaned schema directories.
- [x] **Oxford Kokam Data Expansion**: Downloaded Oxford Battery Degradation Dataset 1 from ORA and added a cleaner for 8 Kokam SLPB533459H4 740 mAh pouch cells, exporting 519 checkpoints and 30s-resampled pseudo-OCV discharge traces in the project schema.
- [x] **Multi-Temperature Calibration Support**: Modified `run_sequential_calibration.py` to auto-detect nominal cell capacity (5.0 Ah for LG M50T, 0.740 Ah for Oxford Kokam, and 2.0 Ah default for Samsung 20R/CALCE) and handle folders with multiple underscores, enabling selective cell calibration via `--folders` flag.
- [x] **Core Simulator Refactoring**: Integrated charge-first protocols and set initial SOC to 0.0. Added extraction mapping for RPT step indices.
- [x] **Dynamic Termination**: Implemented SOH-based early stopping (terminating immediately if SOH < 90%) to save compute resources.
- [x] **Literature-Aligned Calibration Specs**: Configured the active SBI spec around the literature hyperparameter set: SEI diffusivity, SEI partial molar volume, SEI growth activation energy, dead lithium decay, plating rate, positive/negative LAM rates, negative cracking-rate factor, and negative electrode diffusivity activation energy.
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
   - Extend the cumulative predictive check to more cells and temperatures after the CP0..CPK workflow is validated on `25T_1C_Expt5_StandardCycle_cell_D`.
