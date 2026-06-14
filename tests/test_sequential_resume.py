import json
import pytest
import pandas as pd
from pathlib import Path
from calibration.run_sequential_calibration import (
    build_checkpoint_throughput_targets,
    build_active_checkpoints,
    detect_nominal_capacity_ah,
    discover_calibration_checkpoints,
    estimated_total_throughput_per_cycle,
    load_and_filter_trajectory,
)
from calibration.plot_predictive_check import final_checkpoint_reached, select_config_records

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


def test_detect_nominal_capacity_for_supported_datasets():
    assert detect_nominal_capacity_ah("25T_1C_Expt5_StandardCycle_cell_D") == pytest.approx(5.0)
    assert detect_nominal_capacity_ah("40T_DriveCycle_Oxford_Kokam_cell_1") == pytest.approx(0.740)
    assert detect_nominal_capacity_ah("25T_1C_CALCE_cell_A") == pytest.approx(2.0)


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


def test_final_checkpoint_reached_requires_final_checkpoint_and_throughput():
    incomplete = pd.DataFrame(
        [
            {"checkpoint": 1, "throughput_ah": 700.0},
            {"checkpoint": 2, "throughput_ah": 1400.0},
        ]
    )
    reached, reason = final_checkpoint_reached(incomplete, final_checkpoint=3, target_throughput_ah=2000.0)
    assert not reached
    assert "only reached CP2" in reason

    low_throughput = pd.DataFrame(
        [
            {"checkpoint": 3, "throughput_ah": 1500.0},
        ]
    )
    reached, reason = final_checkpoint_reached(low_throughput, final_checkpoint=3, target_throughput_ah=2000.0)
    assert not reached
    assert "below target" in reason

    complete = pd.DataFrame(
        [
            {"checkpoint": 3, "throughput_ah": 1980.0},
        ]
    )
    reached, reason = final_checkpoint_reached(complete, final_checkpoint=3, target_throughput_ah=2000.0)
    assert reached
    assert reason == "complete"


def test_checkpoint_throughput_targets_prefer_total_column():
    summary = pd.DataFrame(
        [
            {"checkpoint": 0, "cycle": 0, "throughput_ah": 0.0},
            {"checkpoint": 1, "cycle": 78, "throughput_ah": 1416.7},
        ]
    )

    targets = build_checkpoint_throughput_targets(summary, "25T_1C_Expt5_cell_D", 5.0)

    assert targets == {0: 0.0, 1: 1416.7}


def test_checkpoint_throughput_targets_use_lg_charge_throughput_directly():
    summary = pd.DataFrame(
        [
            {"checkpoint": 0, "cycle": 0, "Charge Throughput [A h]": 0.0},
            {"checkpoint": 1, "cycle": 78, "Charge Throughput [A h]": 708.35},
        ]
    )

    targets = build_checkpoint_throughput_targets(summary, "25T_1C_Expt5_cell_D", 5.0)

    assert targets == {0: 0.0, 1: pytest.approx(708.35)}


def test_checkpoint_throughput_targets_sum_charge_and_discharge_columns():
    summary = pd.DataFrame(
        [
            {
                "checkpoint": 0,
                "cycle": 0,
                "Cumulative Charge Throughput [A h]": 0.0,
                "Cumulative Discharge Throughput [A h]": 0.0,
            },
            {
                "checkpoint": 1,
                "cycle": 78,
                "Cumulative Charge Throughput [A h]": 710.0,
                "Cumulative Discharge Throughput [A h]": 690.0,
            },
        ]
    )

    targets = build_checkpoint_throughput_targets(summary, "25T_1C_Expt5_cell_D", 5.0)

    assert targets == {0: 0.0, 1: pytest.approx(1400.0)}


def test_checkpoint_throughput_targets_fallback_from_protocol_cycles():
    summary = pd.DataFrame(
        [
            {"checkpoint": 0, "cycle": 0},
            {"checkpoint": 1, "cycle": 78},
        ]
    )

    targets = build_checkpoint_throughput_targets(summary, "25T_1C_Expt5_cell_D", 5.0)

    assert estimated_total_throughput_per_cycle("25T_1C_Expt5_cell_D", 5.0) == 10.0
    assert targets == {0: 0.0, 1: 780.0}
