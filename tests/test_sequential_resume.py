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
