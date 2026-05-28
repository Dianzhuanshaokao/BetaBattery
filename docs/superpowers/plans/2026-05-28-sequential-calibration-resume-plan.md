# Sequential SBI Calibration Auto-Resume Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement auto-resume capability and iteration-wise atomic saving and plotting to the sequential calibration pipeline.

**Architecture:** Extract a testable helper function `load_and_filter_trajectory` in the calibration script. Use TDD to verify the filtering and force-fresh behavior. Update the calibration loop to save progress atomically to JSON and re-render the drift plot at the end of each iteration.

**Tech Stack:** Python, pytest, json, pandas, matplotlib

---

### Task 1: Extract and Test `load_and_filter_trajectory` Helper

**Files:**
- Create: `tests/test_sequential_resume.py`
- Modify: `src/calibration/run_sequential_calibration.py`

- [ ] **Step 1: Write failing tests for resume filtering**

Create `tests/test_sequential_resume.py` with tests for:
1. Fresh start (no file exists).
2. Resume with some completed checkpoints.
3. Force-fresh option ignoring existing file.
4. Parsing error handling (corrupted JSON).

```python
import json
import pytest
from pathlib import Path
from calibration.run_sequential_calibration import load_and_filter_trajectory

def test_load_and_filter_trajectory_no_file(tmp_path):
    traj_path = tmp_path / "trajectory.json"
    all_checkpoints = [1, 2, 3, 4, 5]
    trajectory, remaining = load_and_filter_trajectory(traj_path, all_checkpoints, force_fresh=False)
    assert trajectory == []
    assert remaining == [1, 2, 3, 4, 5]

def test_load_and_filter_trajectory_resume(tmp_path):
    traj_path = tmp_path / "trajectory.json"
    existing_data = [
        {"checkpoint": 1, "cycle": 500, "parameters": {"param1": 1.0}},
        {"checkpoint": 2, "cycle": 1000, "parameters": {"param1": 1.1}}
    ]
    with open(traj_path, "w") as f:
        json.dump(existing_data, f)
        
    all_checkpoints = [1, 2, 3, 4, 5]
    trajectory, remaining = load_and_filter_trajectory(traj_path, all_checkpoints, force_fresh=False)
    assert len(trajectory) == 2
    assert remaining == [3, 4, 5]

def test_load_and_filter_trajectory_force_fresh(tmp_path):
    traj_path = tmp_path / "trajectory.json"
    existing_data = [
        {"checkpoint": 1, "cycle": 500, "parameters": {"param1": 1.0}}
    ]
    with open(traj_path, "w") as f:
        json.dump(existing_data, f)
        
    all_checkpoints = [1, 2, 3, 4, 5]
    trajectory, remaining = load_and_filter_trajectory(traj_path, all_checkpoints, force_fresh=True)
    assert trajectory == []
    assert remaining == [1, 2, 3, 4, 5]

def test_load_and_filter_trajectory_corrupted_json(tmp_path):
    traj_path = tmp_path / "trajectory.json"
    with open(traj_path, "w") as f:
        f.write("invalid json content")
        
    all_checkpoints = [1, 2, 3, 4, 5]
    trajectory, remaining = load_and_filter_trajectory(traj_path, all_checkpoints, force_fresh=False)
    assert trajectory == []
    assert remaining == [1, 2, 3, 4, 5]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sequential_resume.py -v`
Expected: FAIL with "function not defined"

- [ ] **Step 3: Write minimal implementation of `load_and_filter_trajectory`**

In `src/calibration/run_sequential_calibration.py`, add the helper function near the top (e.g., after the imports):

```python
def load_and_filter_trajectory(traj_path: Path, all_checkpoints: list[int], force_fresh: bool = False) -> tuple[list[dict], list[int]]:
    """Loads existing trajectory data and filters the remaining checkpoints to run."""
    trajectory = []
    completed_checkpoints = set()
    
    if traj_path.exists() and not force_fresh:
        try:
            with open(traj_path, "r") as f:
                trajectory = json.load(f)
            for record in trajectory:
                completed_checkpoints.add(record["checkpoint"])
        except Exception as e:
            print(f"Warning: Failed to parse existing trajectory JSON: {e}. Starting fresh.", flush=True)
            trajectory = []
            completed_checkpoints = set()
            
    remaining_checkpoints = [cp for cp in all_checkpoints if cp not in completed_checkpoints]
    return trajectory, remaining_checkpoints
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sequential_resume.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_sequential_resume.py src/calibration/run_sequential_calibration.py
git commit -m "feat: add load_and_filter_trajectory helper and tests"
```

---

### Task 2: Integrate Argument and Filter in Calibration Runner

**Files:**
- Modify: `src/calibration/run_sequential_calibration.py:218-316`

- [ ] **Step 1: Add `--force-fresh` CLI flag and call helper in main**

Modify `main()` in `src/calibration/run_sequential_calibration.py` to add `--force-fresh` parameter to the parser:

```python
    parser.add_argument(
        "--force-fresh",
        action="store_true",
        help="If set, ignore existing trajectory files and start a fresh calibration from scratch."
    )
```

And update the sequential calibration loop setup to:

```python
    # 2. Determine available checkpoints from summary
    first_summary = pd.read_csv(conditions[0]["summary"])
    all_checkpoints = sorted([int(cp) for cp in first_summary["checkpoint"].unique() if cp > 0])
    if args.max_checkpoints is not None:
        all_checkpoints = all_checkpoints[:args.max_checkpoints]
        
    traj_path = results_dir / "parameter_aging_trajectory.json"
    trajectory, available_checkpoints = load_and_filter_trajectory(
        traj_path=traj_path,
        all_checkpoints=all_checkpoints,
        force_fresh=args.force_fresh
    )
    
    print(f"Total available checkpoints: {all_checkpoints}", flush=True)
    print(f"Remaining checkpoints to calibrate: {available_checkpoints}", flush=True)
    
    if not available_checkpoints:
        print("\nAll checkpoints already calibrated. Nothing to do!", flush=True)
        return
        
    # 3. Sequential calibration loop
    calibrator = MultiConditionSBICalibrator(spec_path=str(spec_path), conditions=conditions)
```

And update the iteration loop header:

```python
    for idx, current_max_checkpoint in enumerate(available_checkpoints):
        # Determine current max checkpoint index in the overall checkpoints
        overall_idx = all_checkpoints.index(current_max_checkpoint) + 1
        current_cycle = int(first_summary[first_summary["checkpoint"] == current_max_checkpoint].iloc[0]["cycle"])
        
        print(f"\n--- Iteration {overall_idx}/{len(all_checkpoints)}: Calibrating up to Checkpoint {current_max_checkpoint} (Cycle {current_cycle}) ---", flush=True)
        
        # Build active checkpoints list up to the current one
        active_checkpoints = all_checkpoints[:all_checkpoints.index(current_max_checkpoint) + 1]
```

- [ ] **Step 2: Commit**

```bash
git add src/calibration/run_sequential_calibration.py
git commit -m "feat: integrate force-fresh flag and filter checkpoints on startup"
```

---

### Task 3: Implement Atomic Iteration-Wise Saving and Plotting

**Files:**
- Modify: `src/calibration/run_sequential_calibration.py:307-363`

- [ ] **Step 1: Save atomically and plot inside the iteration loop**

Modify the end of the loop in `main()` of `src/calibration/run_sequential_calibration.py` to perform the atomic write and plot generation:

```python
        # Record iteration information
        record = {
            "checkpoint": current_max_checkpoint,
            "cycle": current_cycle,
            "parameters": calibrated_params
        }
        trajectory.append(record)
        
        print(f"Calibration Complete for Checkpoint {current_max_checkpoint}:", flush=True)
        for name, value in calibrated_params.items():
            print(f"  {name}: {value:.4e}", flush=True)
            
        # 3.3 Atomic save to trajectory JSON
        temp_path = traj_path.with_suffix(".json.tmp")
        try:
            with open(temp_path, "w") as f:
                json.dump(trajectory, f, indent=4)
            import os
            os.replace(temp_path, traj_path)
            print(f"Saved intermediate parameter trajectory to: {traj_path}", flush=True)
        except Exception as e:
            print(f"Warning: Failed to save trajectory JSON atomically: {e}", flush=True)
            
        # 3.4 Update Parameter Drift curves plot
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
                
            for p_idx, name in enumerate(param_names):
                ax = axes[p_idx]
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

Also remove the old trailing plot and save logic outside the loop.

- [ ] **Step 2: Commit**

```bash
git add src/calibration/run_sequential_calibration.py
git commit -m "feat: save trajectory atomically and plot drift curves at the end of every iteration"
```

---

### Task 4: Full Validation

**Files:**
- Test: All tests

- [ ] **Step 1: Run the newly added test suite**

Run: `pytest tests/test_sequential_resume.py -v`
Expected: PASS

- [ ] **Step 2: Run the full test suite**

Run: `pytest`
Expected: PASS
