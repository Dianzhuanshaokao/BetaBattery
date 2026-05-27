# Guide: SBI Calibration with Real Experimental Data

This guide describes how to format real experimental data and execute SBI-based parameter calibration using the **BetaBattery** framework.

---

## 1. Experimental Data Formats

The calibration engine expects two CSV files containing RPT measurements at each cycle checkpoint (e.g., Cycle 10, 20, 30, 40, 50).

### File A: Summary Metrics (`data/experimental_summary_sample.csv`)
Contains global degradation indicators at each RPT checkpoint.
- **Required Columns**:
  - `checkpoint`: Index of the checkpoint (e.g., `1, 2, 3...`)
  - `cycle`: Cycle number (e.g., `10, 20, 30...`)
  - `soh_pct`: State of Health (%) based on capacity retention
  - `dcir_ohm`: Ohmic resistance / DCIR (Ohms) computed from RPT pulses

#### Example Structure:
```csv
checkpoint,cycle,soh_pct,dcir_ohm
1,10,100.02,0.0316
2,20,95.86,0.0321
3,30,90.91,0.0323
4,40,85.27,0.0332
5,50,78.26,0.0358
```

---

### File B: High-Resolution Traces (`data/experimental_traces_sample.csv`)
Contains the full capacity-voltage curve of the low-rate (0.1C) discharge trace at each RPT checkpoint.
- **Required Columns**:
  - `checkpoint`: Index of the checkpoint matching File A (e.g., `1, 2, 3...`)
  - `voltage_v`: Terminal voltage (V) during discharge
  - `capacity_ah`: Discharge capacity (Ah) starting from 0.0

#### Example Structure:
```csv
checkpoint,voltage_v,capacity_ah
1,4.182,0.0025
1,4.177,0.0041
...
2,4.152,0.0031
2,4.148,0.0055
```

---

## 2. API Usage & Python Integration

A helper function `extract_features_from_experimental_data` is available in `src/calibration/sbi_engine.py` to automatically load, smooth, differentiate, and extract $dQ/dV$ peak features from your experimental CSVs.

```python
from calibration.sbi_engine import extract_features_from_experimental_data, SBICalibrator

# 1. Parse real data into the 1D SBI feature vector (SOH, DCIR, peak V, peak H, area)
checkpoints = [1, 2, 3, 4, 5]
x_obs = extract_features_from_experimental_data(
    summary_csv_path="data/experimental_summary.csv",
    traces_csv_path="data/experimental_traces.csv",
    checkpoints=checkpoints,
    window_size=5  # Smoothing moving-window size
)

# 2. Initialize the calibrator using your parameter search specification
calibrator = SBICalibrator(spec_path="configs/calibration_spec.json")

# 3. Perform Bayesian Inference to estimate parameters (e.g. using 500 simulations)
calibrated_params = calibrator.calibrate(
    x_obs=x_obs,
    n_simulations=500,
    n_jobs=10  # Parallel threads
)

print(calibrated_params)
```

---

## 3. How to Run Calibration

1. Place your real data files in the `data/` folder:
   - `data/experimental_summary.csv`
   - `data/experimental_traces.csv`
2. Configure your calibration parameter search space in `configs/calibration_spec.json`.
3. Run the calibration script using Python:
   - **Local CLI command**:
     ```bash
     python src/calibration/run_sbi_calibration.py \
         --summary data/experimental_summary_sample.csv \
         --traces data/experimental_traces_sample.csv \
         --output results/calibrated_parameters.json \
         --simulations 500 \
         --jobs 10
     ```
4. Run the calibration using the pre-configured Slurm script:
   - Submit the batch job:
     ```bash
     sbatch slurm/run_sbi_calibration.sbatch
     ```
   - Monitor the job status:
     ```bash
     squeue -u zxsun
     ```
   - Once completed, the estimated parameter values will be stored as a structured JSON file at:
     ```
     results/calibrated_parameters.json
     ```

