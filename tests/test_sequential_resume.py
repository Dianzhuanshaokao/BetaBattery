import json
import pytest
from pathlib import Path
from calibration.run_sequential_calibration import (
    build_active_checkpoints,
    discover_calibration_checkpoints,
    load_and_filter_trajectory,
)
from calibration.plot_predictive_check import select_config_records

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


def test_build_active_checkpoints_includes_checkpoint_zero_anchor():
    assert build_active_checkpoints([0, 1, 2, 3], 0) == [0]
    assert build_active_checkpoints([0, 1, 2, 3], 2) == [0, 1, 2]


def test_discover_calibration_checkpoints_treats_max_as_checkpoint_id():
    summary = [{"checkpoint": cp} for cp in [0, 1, 2, 3, 4]]

    assert discover_calibration_checkpoints(summary, max_checkpoint=3) == [0, 1, 2, 3]


def test_select_config_records_requires_each_checkpoint_config():
    trajectory = [
        {"checkpoint": 0, "parameters": {"p": 0}},
        {"checkpoint": 1, "parameters": {"p": 1}},
        {"checkpoint": 2, "parameters": {"p": 2}},
        {"checkpoint": 3, "parameters": {"p": 3}},
    ]

    records = select_config_records(trajectory, max_checkpoint=3)

    assert [r["checkpoint"] for r in records] == [0, 1, 2, 3]


def test_select_config_records_rejects_missing_checkpoint_config():
    trajectory = [
        {"checkpoint": 0, "parameters": {"p": 0}},
        {"checkpoint": 2, "parameters": {"p": 2}},
    ]

    with pytest.raises(ValueError, match="Missing calibrated config"):
        select_config_records(trajectory, max_checkpoint=2)
