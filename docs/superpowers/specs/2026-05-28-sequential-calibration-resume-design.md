# Design Spec: Sequential SBI Calibration Auto-Resume and Iteration-Wise Saving

This document details the design for adding automatic checkpoint recovery (resume) and iteration-wise atomic saving/plotting to the sequential SBI calibration pipeline.

## 1. Requirements & User Preferences

* **Auto-Resume**: Detect if `results/parameter_aging_trajectory.json` already exists. If it does, automatically load the completed checkpoints and resume calibration from the first missing checkpoint, skipping completed ones.
* **CLI Option**: Support a `--force-fresh` flag to bypass resume behavior and start the calibration entirely from scratch.
* **Iteration-Wise Saving**: Save the trajectory file and update the parameter drift plot *after every completed iteration*, instead of doing it only at the very end of all iterations.
* **Atomic Writes**: Protect the trajectory file from corruption (e.g. if the job gets cancelled mid-write) by writing to a `.tmp` file and atomically replacing the target file using `os.replace`.

## 2. Component Design & Changes

### Changes to `src/calibration/run_sequential_calibration.py`

#### Argument Parser Modification
Add the `--force-fresh` flag:
```python
parser.add_argument(
    "--force-fresh",
    action="store_true",
    help="If set, ignore existing trajectory files and start a fresh calibration from scratch."
)
```

#### Startup Trajectory & Resume Loading
Load intermediate progress if available:
```python
trajectory = []
completed_checkpoints = set()

traj_path = results_dir / "parameter_aging_trajectory.json"
if traj_path.exists() and not args.force_fresh:
    try:
        with open(traj_path, "r") as f:
            trajectory = json.load(f)
        for record in trajectory:
            completed_checkpoints.add(record["checkpoint"])
        print(f"Loaded existing trajectory with {len(trajectory)} completed checkpoints: {sorted(list(completed_checkpoints))}", flush=True)
    except Exception as e:
        print(f"Warning: Failed to parse existing trajectory JSON: {e}. Starting fresh.", flush=True)
        trajectory = []
```

#### Available Checkpoint Filtering
Filter `available_checkpoints` to exclude already completed checkpoints:
```python
# Available checkpoints discover logic
first_summary = pd.read_csv(conditions[0]["summary"])
all_checkpoints = sorted([int(cp) for cp in first_summary["checkpoint"].unique() if cp > 0])
if args.max_checkpoints is not None:
    all_checkpoints = all_checkpoints[:args.max_checkpoints]

available_checkpoints = [cp for cp in all_checkpoints if cp not in completed_checkpoints]
print(f"Total checkpoints: {all_checkpoints}", flush=True)
print(f"Checkpoints remaining to calibrate: {available_checkpoints}", flush=True)

if not available_checkpoints:
    print("\nAll checkpoints already calibrated. Nothing to do!", flush=True)
    return
```

#### Iteration Loop & Saving logic
Inside the loop over remaining checkpoints, after calibration is complete for checkpoint `current_max_checkpoint`:
1. Record iteration information in the trajectory.
2. Save the trajectory atomically:
```python
# Write atomically using os.replace
temp_path = traj_path.with_suffix(".json.tmp")
with open(temp_path, "w") as f:
    json.dump(trajectory, f, indent=4)
import os
os.replace(temp_path, traj_path)
print(f"Saved intermediate parameter trajectory to: {traj_path}", flush=True)
```
3. Dynamically re-render and overwrite the plot:
```python
# Plot Parameter Drift curves immediately
try:
    df_traj = []
    for r in trajectory:
        row = {"cycle": r["cycle"], "checkpoint": r["checkpoint"]}
        row.update(r["parameters"])
        df_traj.append(row)
    df_traj = pd.DataFrame(df_traj)
    
    param_names = list(trajectory[0]["parameters"].keys())
    fig, axes = plt.subplots(len(param_names), 1, figsize=(8, 2.5 * len(param_names)), sharex=True)
    if len(param_names) == 1:
        axes = [axes]
        
    for idx, name in enumerate(param_names):
        ax = axes[idx]
        ax.plot(df_traj["cycle"], df_traj[name], marker='o', color='#1f77b4', lw=2)
        ax.set_ylabel(name, fontsize=10, fontweight='bold')
        ax.grid(True, linestyle="--", alpha=0.5)
        
    axes[-1].set_xlabel("Cycles", fontsize=11, fontweight='bold')
    fig.suptitle("Physical Parameter Drift over Aging Cycles", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    drift_plot_path = results_dir / "parameter_drift_curves.png"
    fig.savefig(drift_plot_path, dpi=150)
    plt.close(fig)
    print(f"Updated parameter drift visualization at: {drift_plot_path}", flush=True)
except Exception as e:
    print(f"Warning: Failed to update drift plot: {e}", flush=True)
```

## 3. Verification Plan

1. **Dry-run verification**: Test running with a dummy/empty JSON trajectory.
2. **Fresh calibration test**: Verify `--force-fresh` ignores existing data.
3. **Resume test**: Manually construct a dummy `parameter_aging_trajectory.json` with checkpoint 1 results, and verify that the run skips checkpoint 1 and starts immediately at checkpoint 2.
4. **Atomic write validation**: Confirm that file renaming and plot updates complete successfully on every iteration.
