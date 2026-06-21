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
│   ├── sampling_cpu.sbatch              # CPU shard sampling entry for surrogate training data
│   ├── run_sequential_calibration.sbatch # Sequential RPT calibration entry
│   └── train_validate_gpu.sbatch        # GPU surrogate training, inverse fit, and validation
├── src/
│   ├── calibration/
│   │   ├── run_sequential_calibration.py # Cumulative RPT checkpoint calibration
│   │   ├── run_surrogate_calibration.py  # Surrogate sampling, training, inversion, and validation
│   │   ├── sbi_engine.py                 # SBI priors, feature extraction, and loss utilities
│   │   ├── surrogate_result_index.py     # JSON/HTML index for surrogate sampling artifacts
│   │   └── plot_predictive_check.py      # Validation utility comparing cumulative configs
│   └── degradation/
│   │   ├── simulator.py              # DFN simulator with customized degradation physics
│   │   └── rpt_features.py           # Feature extractors (SOH, dQ/dV peaks, DCIR)
├── tests/                            # PyTest suite for calibration and simulator mechanics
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

### 2. Run CPU Surrogate Sampling
To generate the forward-simulation dataset for surrogate calibration, submit the CPU sampling script to one CPU node:
```bash
sbatch -w c10 slurm/sampling_cpu.sbatch
```
By default this targets `25T_1C_Expt5_StandardCycle_cell_D`, uses all available checkpoints, fixes the solver preference to `IDAKLUSolver`, uses 64 worker processes, and writes shard files into `results/surrogate_calibration/sample_shards/`.

Each successful sampling run refreshes:
- `results/surrogate_calibration/sample_index.json`
- `results/surrogate_calibration/index.html`

After at least one valid shard exists, a later shard can sample inside a data-driven feasible proposal box fitted to existing valid theta samples:
```bash
PROPOSAL_FROM_EXISTING=1 SHARD_INDEX=1 sbatch -w c11 slurm/sampling_cpu.sbatch
```
The proposal bounds use configurable quantiles and margin through `PROPOSAL_Q_LOW`, `PROPOSAL_Q_HIGH`, and `PROPOSAL_MARGIN`. Existing shard files are not overwritten.

### 3. Train and Validate the Surrogate on a GPU Node
After CPU sampling finishes, train the forward surrogate, invert parameters, and run PyBaMM validation:
```bash
sbatch slurm/train_validate_gpu.sbatch
```
The Slurm script reads sample shards from `results/surrogate_calibration/sample_shards/`, writes logs under `logs/`, and stores all surrogate artifacts under `results/surrogate_calibration/`.

### 4. Run Sequential RPT Checkpoint Calibration
To calibrate degradation parameters with an expanding RPT observation window, run the sequential RPT calibration pipeline:
```bash
python src/calibration/run_sequential_calibration.py --folders "25T_1C_Expt5_StandardCycle_cell_D" --max-checkpoints 3
```
For Slurm:
```bash
sbatch slurm/run_sequential_calibration.sbatch
```

The sequential pipeline uses a **cumulative calibration** interpretation. CP0 estimates the initial parameter vector from observed checkpoint-zero data. CP1 uses observed CP0..CP1, CP2 uses CP0..CP2, and so on. Each iteration starts from the same checkpoint-zero initial state and simulates forward to the target cumulative throughput for the current checkpoint.

Checkpoint alignment is based on throughput capacity when available, not nominal cycle count. `Cycle Number` is still retained as metadata for cross-checking experimental schedules. Simulated summaries record both `throughput_ah` and `target_throughput_ah` so alignment error can be inspected.

The active feature contract is now based on the low-rate full charge/discharge RPT curve. PUL pulse trains are excluded from calibration. The weighted MPE loss is:
`1/2 MPE_SOH + 1/8 MPE_LAM_PE + 1/8 MPE_LLI + 1/8 MPE_LAM_NE + 1/8 MPE_dQ/dV_peak_voltage`.

CP0 must come from a real BOL/RPT simulation. The old CP0 placeholder vector has been removed from `extract_simulation_features`, so missing checkpoint-zero simulator output is filtered or penalized like any other missing checkpoint. When `include_bol_rpt=True`, `ProtocolConfig` uses the configured RPT steps and extractors for CP0 unless explicit BOL steps are supplied.

The default RPT uses two complete low-rate diagnostic cycles. The first is rest, 0.1C charge, CV hold, rest, and 0.1C discharge; it supplies capacity and dQ/dV features. The second repeats the sequence at 0.3C. `dcir_ohm` is the 50% SOC difference between the two discharge voltages divided by their actual mean-current difference. It remains a diagnostic column and is not part of the active calibration loss.

The active prior is uniform over the configured bounds in `configs/calibration_spec.json`. The current spec tracks literature-relevant degradation parameters around `OKane2023`, including SEI transport/growth terms, dead lithium decay, plating rate, positive/negative LAM rates, negative cracking-rate factor, and negative electrode diffusivity activation energy.

### 5. Train a Forward Surrogate before Parameter Inversion
Before direct parameter identification, the project can train a neural forward surrogate from random simulator samples:
```bash
python src/calibration/run_surrogate_calibration.py \
  --folders "25T_1C_Expt5_StandardCycle_cell_D" \
  --max-checkpoints 3 \
  --simulations 200 \
  --jobs 8
```
This workflow first samples parameter vectors from the configured uniform bounds or an optional feasible proposal box, runs PyBaMM forward simulations, filters failed samples, and trains a neural network to predict RPT features from model parameters. After the forward network is trained, it is frozen and optimized inversely against the real RPT features to predict a parameter vector. The predicted vector is then validated once with a real PyBaMM run and the validation status is written under `results/surrogate_calibration/`.

---

## 📈 Current Project Progress
- [x] **LG M50T Focus Cell Selected**: Current calibration work targets `25T_1C_Expt5_StandardCycle_cell_D`.
- [x] **Surrogate-First Calibration Direction**: The active route is forward simulation sampling, surrogate training, inverse parameter prediction, and PyBaMM validation. The old per-checkpoint incremental SBI route is no longer the main path.
- [x] **Real CP0 Feature Contract**: CP0 now uses real BOL/RPT simulator outputs. Placeholder CP0 simulator features have been removed.
- [x] **BOL/RPT Protocol Support**: `ProtocolConfig` supports `include_bol_rpt`, explicit BOL steps, BOL extractors, and RPT-backed CP0 defaults.
- [x] **PUL Removed from Active Calibration**: Expt5 now uses paired 0.1C and 0.3C full charge/discharge RPT cycles; PUL pulse trains are excluded from configs and the active loss.
- [x] **Feasible Proposal Sampling**: `run_surrogate_calibration.py` can build a narrower proposal box from existing valid theta shards using configurable quantiles and margin.
- [x] **Shard Safety**: Sampling refuses to overwrite an existing `shard_*.npz` file.
- [x] **Result Indexing**: `surrogate_result_index.py` generates `sample_index.json` and `index.html` with shard counts, theta/feature statistics, and visualization links.
- [x] **Sampling Slurm Refresh**: `slurm/sampling_cpu.sbatch` refreshes the surrogate result index after each sampling run.
- [x] **Calibration Bounds Updated**: `configs/calibration_spec.json` narrows selected activation-energy ranges based on the current feasible sampling direction.
- [x] **Focused Test Coverage**: Tests cover CP0/BOL behavior, low-rate RPT config, missing CP0 feature filtering, feasible proposal construction, shard overwrite refusal, and result indexing.

---

## 📋 Future To-Dos & Next Steps

1. **Expand Valid Surrogate Shards**:
   - Continue CPU sampling on c10/c11 with `MAX_CHECKPOINTS=all`, `SOLVER=idaklu`, and separate `SHARD_INDEX` values.
   - Use `PROPOSAL_FROM_EXISTING=1` only after enough valid broad-prior samples exist.

2. **Inspect the Surrogate Result Index**:
   - Open `results/surrogate_calibration/index.html` after each sampling run to check valid sample counts, parameter coverage, feature ranges, and generated visualization artifacts.

3. **Train and Validate the Forward Surrogate**:
   - Train on the refreshed shard set, invert against the target LG M50T observation vector, and validate the predicted parameters with a real PyBaMM run.

4. **Posterior Predictive Validation**:
   - Compare the calibrated parameter vector against observed CP0..CPK SOH and resistance trends for `25T_1C_Expt5_StandardCycle_cell_D`.

5. **Broaden After the Focus Cell Is Stable**:
   - Reuse the same workflow for additional LG M50T cells and temperatures once the focus-cell surrogate and validation loop is stable.
