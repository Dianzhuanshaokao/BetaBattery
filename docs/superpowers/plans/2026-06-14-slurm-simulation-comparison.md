# Slurm Simulation & Experimental Data Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a script run_single_comparison.py and run_single_comparison.sbatch to run a single PyBaMM degradation simulation on Slurm (specifically on node c9) with CLI-defined parameters, and plot the SOH, LLI, LAM_NE, LAM_PE, R, and dQ/dV comparison with experimental data.

**Architecture:** A Python script parses CLI parameter arguments (mapping dynamically to calibration_spec.json), runs the simulator with these overridden parameters, loads standard cycle experimental data, computes errors, and generates a 2x3 comparison grid image. A Slurm script schedules this job specifically to the c9 node.

**Tech Stack:** Python, PyBaMM, Pandas, Numpy, Matplotlib, Slurm

---

### Task 1: Scaffolding and CLI Parameter Parsing

**Files:**
- Create: `src/calibration/run_single_comparison.py`
- Test: `tests/test_single_comparison.py`

- [ ] **Step 1: Write the failing test**
Create the test file `tests/test_single_comparison.py` to test the parameter decoding and argument parsing helper functions.
```python
import pytest
import sys
from pathlib import Path

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from calibration.run_single_comparison import parse_and_decode_args

def test_parse_and_decode_args():
    # Test decoding with a subset of CLI arguments
    argv = [
        "--sei_lithium_diffusivity", "-20.0",
        "--sei_growth_activation_energy", "35000.0"
    ]
    overrides = parse_and_decode_args(argv)
    
    # Check that keys are mapped correctly to their literature/model targets
    assert "Inner SEI lithium interstitial diffusivity [m2.s-1]" in overrides
    assert overrides["Inner SEI lithium interstitial diffusivity [m2.s-1]"] == 10 ** -20.0
    
    assert "SEI growth activation energy [J.mol-1]" in overrides
    assert overrides["SEI growth activation energy [J.mol-1]"] == 35000.0
```

- [ ] **Step 2: Run test to verify it fails**
Run command:
```bash
rtk pytest tests/test_single_comparison.py::test_parse_and_decode_args -v
```
Expected output: Fail due to `ModuleNotFoundError: No module named 'calibration.run_single_comparison'` (or import error).

- [ ] **Step 3: Write minimal implementation**
Create `src/calibration/run_single_comparison.py` and implement the basic skeleton with CLI parser and parameter decoder.
```python
import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

def load_calibration_spec():
    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        return json.load(f)

def parse_and_decode_args(argv=None):
    spec = load_calibration_spec()
    parser = argparse.ArgumentParser(description="Run single simulation with custom parameters.")
    
    # Dynamically add arguments from spec
    for p in spec:
        name = p["name"]
        bounds = p["bounds"]
        transform = p.get("transform", "linear")
        parser.add_argument(f"--{name}", type=float, help=f"{p.get('literature_label', name)} (transform: {transform}, bounds: {bounds})")
        
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt5_StandardCycle_cell_D")
    parser.add_argument("--output-plot", type=str, default="results/simulation_comparison.png")
    parser.add_argument("--n-checkpoints", type=int, default=15)
    
    args = parser.parse_args(argv)
    
    # Decode parameters to pybamm names
    parameter_overrides = {}
    args_dict = vars(args)
    for p in spec:
        name = p["name"]
        val_raw = args_dict.get(name)
        if val_raw is not None:
            transform = p.get("transform", "linear")
            if transform == "log10":
                val = 10 ** float(val_raw)
            else:
                val = float(val_raw)
            for target in p.get("targets", []):
                parameter_overrides[target] = val
                
    return parameter_overrides

if __name__ == "__main__":
    parse_and_decode_args()
```

- [ ] **Step 4: Run test to verify it passes**
Run command:
```bash
rtk pytest tests/test_single_comparison.py::test_parse_and_decode_args -v
```
Expected output: PASS.

- [ ] **Step 5: Commit changes**
```bash
rtk git add tests/test_single_comparison.py src/calibration/run_single_comparison.py
rtk git commit -m "feat: add CLI argument parser and test for run_single_comparison"
```

---

### Task 2: Simulator Integration and Execution

**Files:**
- Modify: `src/calibration/run_single_comparison.py`
- Test: `tests/test_single_comparison.py`

- [ ] **Step 1: Write a test for simulation execution**
Add a test function in `tests/test_single_comparison.py` that verifies we can invoke the simulator with a fast config (coarse grid, few checkpoints).
```python
from degradation.simulator import CoupledDegradationSimulator
from calibration.run_single_comparison import run_simulation_with_overrides

def test_run_simulation_with_overrides():
    # Coarse config for extremely fast simulation
    overrides = {
        "Inner SEI lithium interstitial diffusivity [m2.s-1]": 1e-22
    }
    
    # Run simulation for 1 checkpoint
    df_summary, df_traces, df_features = run_simulation_with_overrides(
        overrides=overrides,
        cell_folder="25T_1C_Expt5_StandardCycle_cell_D",
        n_checkpoints=1,
        cycles_per_checkpoint=1 # fast test run
    )
    
    assert not df_summary.empty
    assert "soh_pct" in df_summary.columns
    assert "lli_pct" in df_summary.columns
    assert "lam_ne_pct" in df_summary.columns
    assert "lam_pe_pct" in df_summary.columns
    assert "dcir_ohm" in df_summary.columns
```

- [ ] **Step 2: Run test to verify it fails**
Run command:
```bash
rtk pytest tests/test_single_comparison.py::test_run_simulation_with_overrides -v
```
Expected output: Fail because `run_simulation_with_overrides` is not defined.

- [ ] **Step 3: Implement `run_simulation_with_overrides`**
Add the helper to run the simulation in `src/calibration/run_single_comparison.py`.
```python
from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
import pandas as pd
from calibration.run_sequential_calibration import (
    build_checkpoint_throughput_targets,
    estimated_total_throughput_per_cycle,
    detect_nominal_capacity_ah
)

def run_simulation_with_overrides(overrides, cell_folder, n_checkpoints=15, cycles_per_checkpoint=78):
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        
    nominal_capacity = detect_nominal_capacity_ah(cell_folder)
    
    # Get temperature from folder name or default
    temp = 25.0
    try:
        if "T_" in cell_folder:
            temp = float(cell_folder.split("_")[0].replace("T", ""))
    except Exception:
        pass
        
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = temp + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = temp + 273.15
    model_config.early_stopping_soh_threshold = 30.0
    
    # Try loading experimental data for throughput alignment
    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / cell_folder
    summary_path = cell_dir / "summary.csv"
    
    throughput_targets = {}
    if summary_path.exists():
        sum_df = pd.read_csv(summary_path)
        throughput_targets = build_checkpoint_throughput_targets(sum_df, cell_folder, nominal_capacity)
        
    protocol = ProtocolConfig(
        cycles_per_checkpoint=cycles_per_checkpoint,
        n_checkpoints=n_checkpoints,
        checkpoint_throughput_targets_ah=throughput_targets,
        estimated_throughput_per_ageing_cycle_ah=estimated_total_throughput_per_cycle(cell_folder, nominal_capacity),
        rpt_config="short"
    )
    
    # Force coarse grid in tests to be fast
    if cycles_per_checkpoint == 1:
        model_config.var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
        
    simulator = CoupledDegradationSimulator(model_config, protocol)
    df_summary, df_traces, df_features = simulator.run(parameter_overrides=overrides)
    return df_summary, df_traces, df_features
```

- [ ] **Step 4: Run test to verify it passes**
Run command:
```bash
rtk pytest tests/test_single_comparison.py::test_run_simulation_with_overrides -v
```
Expected output: PASS.

- [ ] **Step 5: Commit changes**
```bash
rtk git add tests/test_single_comparison.py src/calibration/run_single_comparison.py
rtk git commit -m "feat: add simulation runner and test"
```

---

### Task 3: Data Loading, Metric Computation & Plotting

**Files:**
- Modify: `src/calibration/run_single_comparison.py`
- Test: `tests/test_single_comparison.py`

- [ ] **Step 1: Write a test for comparing and plotting**
Add a test verifying comparison plot generation.
```python
import os
from calibration.run_single_comparison import compare_and_plot

def test_compare_and_plot(tmp_path):
    import pandas as pd
    import numpy as np
    
    # Mock dataframes for fast testing
    sim_summary = pd.DataFrame({
        "checkpoint": [0, 1],
        "cycle": [0, 10],
        "throughput_ah": [0.0, 10.0],
        "soh_pct": [100.0, 99.0],
        "lli_pct": [0.0, 1.0],
        "lam_ne_pct": [0.0, 0.5],
        "lam_pe_pct": [0.0, 0.3],
        "dcir_ohm": [0.03, 0.031]
    })
    
    # Mock traces (must contain checkpoints)
    sim_traces = pd.DataFrame({
        "checkpoint": [1, 1],
        "trace_role": ["low_rate_discharge", "low_rate_discharge"],
        "time_s": [0, 10],
        "current_a": [-0.5, -0.5],
        "voltage_v": [4.2, 2.5],
        "capacity_ah": [0.0, 5.0]
    })
    
    output_png = tmp_path / "test_comparison.png"
    
    compare_and_plot(
        sim_summary=sim_summary,
        sim_traces=sim_traces,
        cell_folder="25T_1C_Expt5_StandardCycle_cell_D",
        output_plot=str(output_png)
    )
    
    assert output_png.exists()
```

- [ ] **Step 2: Run test to verify it fails**
Run command:
```bash
rtk pytest tests/test_single_comparison.py::test_compare_and_plot -v
```
Expected output: Fail because `compare_and_plot` is not defined.

- [ ] **Step 3: Implement comparison and plotting**
In `src/calibration/run_single_comparison.py`, implement `compare_and_plot` and the `main()` orchestration function.
```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from degradation.rpt_features import compute_dqdv_curve
from calibration.plot_predictive_check import add_checkpoint_zero_baseline, apply_experimental_cycle_numbers

def compare_and_plot(sim_summary, sim_traces, cell_folder, output_plot):
    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / cell_folder
    exp_summary_path = cell_dir / "summary.csv"
    exp_traces_path = cell_dir / "traces.csv"
    
    if not exp_summary_path.exists() or not exp_traces_path.exists():
        print(f"Experimental data not found at {cell_dir}. Plotting simulation only.", flush=True)
        exp_summary = pd.DataFrame()
        exp_traces = pd.DataFrame()
    else:
        exp_summary = pd.read_csv(exp_summary_path)
        exp_traces = pd.read_csv(exp_traces_path)
        
    # Align cycle/throughput numbers
    if not exp_summary.empty:
        sim_summary = add_checkpoint_zero_baseline(sim_summary, exp_summary)
        sim_summary = apply_experimental_cycle_numbers(sim_summary, exp_summary)
        max_cp = int(sim_summary["checkpoint"].max())
        exp_summary = exp_summary[exp_summary["checkpoint"] <= max_cp]
        x_col = "throughput_ah" if "throughput_ah" in exp_summary.columns else "cycle"
        x_label = "Throughput (Ah)" if x_col == "throughput_ah" else "Cycle Number"
    else:
        x_col = "cycle"
        x_label = "Cycle Number"
        
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # List of metrics for the first 5 plots
    metrics = [
        ("soh_pct", "State of Health (SOH)", "SOH (%)", axes[0, 0]),
        ("lli_pct", "Loss of Lithium Inventory (LLI)", "LLI (%)", axes[0, 1]),
        ("dcir_ohm", "Ohmic Resistance (R)", "DCIR (Ohm)", axes[0, 2]),
        ("lam_ne_pct", "Loss of Active Material in NE", "LAM NE (%)", axes[1, 0]),
        ("lam_pe_pct", "Loss of Active Material in PE", "LAM PE (%)", axes[1, 1]),
    ]
    
    for key, title, ylabel, ax in metrics:
        if not exp_summary.empty and key in exp_summary.columns:
            ax.plot(exp_summary[x_col], exp_summary[key], "ko-", label="Experimental", markersize=6, lw=1.5)
        if key in sim_summary.columns:
            ax.plot(sim_summary[x_col], sim_summary[key], "r^-", label="Simulation", markersize=6, lw=2)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend()
        
    # Plot 6: dQ/dV comparison at the latest checkpoint
    ax_dqdv = axes[1, 2]
    try:
        latest_cp = int(sim_summary["checkpoint"].max())
        sim_trace_latest = sim_traces[
            (sim_traces["checkpoint"] == latest_cp) &
            (sim_traces["trace_role"] == "low_rate_discharge")
        ]
        
        if not sim_trace_latest.empty:
            sim_curve = compute_dqdv_curve(sim_trace_latest, window_size=5)
            ax_dqdv.plot(sim_curve.voltage_grid_v, sim_curve.dq_dv, "r-", label=f"Simulation (CP{latest_cp})", lw=2)
            
        if not exp_traces.empty:
            exp_trace_latest = exp_traces[
                (exp_traces["checkpoint"] == latest_cp) &
                (exp_traces["trace_role"] == "low_rate_discharge")
            ]
            if not exp_trace_latest.empty:
                exp_curve = compute_dqdv_curve(exp_trace_latest, window_size=5)
                ax_dqdv.plot(exp_curve.voltage_grid_v, exp_curve.dq_dv, "k-", label=f"Experimental (CP{latest_cp})", lw=1.5)
                
        ax_dqdv.set_title(f"dQ/dV Curve Comparison (CP{latest_cp})", fontsize=12, fontweight="bold")
        ax_dqdv.set_xlabel("Voltage (V)")
        ax_dqdv.set_ylabel("dQ/dV (Ah/V)")
        ax_dqdv.grid(True, linestyle="--", alpha=0.5)
        ax_dqdv.legend()
        
    except Exception as e:
        ax_dqdv.text(0.5, 0.5, f"dQ/dV error:\n{e}", ha="center", va="center", color="red")
        print(f"Warning: dQ/dV plotting failed: {e}")
        
    plt.tight_layout()
    Path(output_plot).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {output_plot}", flush=True)

def main():
    overrides = parse_and_decode_args()
    
    # Get other CLI options
    spec = load_calibration_spec()
    parser = argparse.ArgumentParser()
    for p in spec:
        name = p["name"]
        parser.add_argument(f"--{name}", type=float)
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt5_StandardCycle_cell_D")
    parser.add_argument("--output-plot", type=str, default="results/simulation_comparison.png")
    parser.add_argument("--n-checkpoints", type=int, default=15)
    
    args, _ = parser.parse_known_args()
    
    print(f"Running simulation for {args.cell_folder} up to {args.n-checkpoints} checkpoints...", flush=True)
    df_summary, df_traces, df_features = run_simulation_with_overrides(
        overrides=overrides,
        cell_folder=args.cell_folder,
        n_checkpoints=args.n_checkpoints,
        cycles_per_checkpoint=78
    )
    
    print("Generating comparison plots...", flush=True)
    compare_and_plot(df_summary, df_traces, args.cell_folder, args.output_plot)
    print("Simulation & comparison completed successfully!", flush=True)

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**
Run command:
```bash
rtk pytest tests/test_single_comparison.py -v
```
Expected output: PASS (both tests).

- [ ] **Step 5: Commit changes**
```bash
rtk git add tests/test_single_comparison.py src/calibration/run_single_comparison.py
rtk git commit -m "feat: implement compare_and_plot and main entry point"
```

---

### Task 4: Slurm Script Configuration

**Files:**
- Create: `slurm/run_single_comparison.sbatch`

- [ ] **Step 1: Create the sbatch file**
Create `slurm/run_single_comparison.sbatch` with node targeting options.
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

# Run simulation and comparison with passed arguments
python src/calibration/run_single_comparison.py "$@"
```

- [ ] **Step 2: Run a quick test of the Slurm script**
Make sure logs directory exists and run a test command using sbatch with minimal checkpoints to verify.
Run:
```bash
mkdir -p logs
rtk sbatch slurm/run_single_comparison.sbatch --n-checkpoints 2 --sei_lithium_diffusivity -20.0
```
Expected output: Job submitted with a job ID.

- [ ] **Step 3: Commit changes**
```bash
rtk git add slurm/run_single_comparison.sbatch
rtk git commit -m "feat: add Slurm sbatch script for single comparison"
```
