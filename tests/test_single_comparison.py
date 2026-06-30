import pytest
import sys
import json
from pathlib import Path

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from calibration.run_single_comparison import (
    build_protocol_for_cell,
    parse_and_decode_args,
    parse_cli_args,
    run_simulation_with_overrides,
)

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


def test_parse_cli_args_decodes_overrides_and_runtime_options():
    overrides, args = parse_cli_args([
        "--sei_lithium_diffusivity", "-20.0",
        "--n-checkpoints", "3",
        "--output-plot", "results/simulation_comparison.png",
    ])

    assert overrides["Inner SEI lithium interstitial diffusivity [m2.s-1]"] == 10 ** -20.0
    assert args.n_checkpoints == 3
    assert args.output_plot == "results/simulation_comparison.png"


def test_build_protocol_for_expt5_standard_cycle_uses_condition_specific_steps():
    protocol = build_protocol_for_cell(
        cell_folder="25T_1C_Expt5_StandardCycle_cell_D",
        n_checkpoints=15,
        cycles_per_checkpoint=78,
        nominal_capacity=5.0,
    )

    assert protocol.cycles_per_checkpoint == 78
    assert protocol.n_checkpoints == 15
    assert protocol.ageing_cycle_steps == [
        "Charge at 0.3C until 4.2V",
        "Hold at 4.2V until C/100",
        "Rest for 30 minutes",
        "Discharge at 1C until 2.5V",
        "Rest for 30 minutes",
    ]


def test_build_protocol_for_comparison_includes_real_checkpoint_zero_rpt():
    protocol = build_protocol_for_cell(
        cell_folder="25T_1C_Expt5_StandardCycle_cell_D",
        n_checkpoints=15,
        cycles_per_checkpoint=78,
        nominal_capacity=5.0,
    )

    assert protocol.include_bol_rpt is True
    assert protocol.bol_steps == protocol.rpt_steps
    assert protocol.bol_extractors == protocol.rpt_extractors


def test_build_protocol_for_oxford_uses_characterisation_rpt():
    protocol = build_protocol_for_cell(
        cell_folder="40T_DriveCycle_Oxford_Kokam_cell_1",
        n_checkpoints=3,
        cycles_per_checkpoint=100,
        nominal_capacity=0.740,
    )

    assert protocol.include_bol_rpt is True
    assert protocol.ageing_cycle_steps == [
        "Charge at 2C for 3 hours or until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 1C for 3 hours or until 2.7 V",
        "Rest for 30 minutes",
    ]
    assert protocol.rpt_steps[0] == "Charge at 1C for 3 hours or until 4.2 V"
    assert protocol.rpt_steps[-1] == "Discharge at C/18.5 for 24 hours or until 2.7 V"
    assert protocol.rpt_extractors["include_resistance"] is False
    assert "fixed_r50_ohm" not in protocol.rpt_extractors


def test_build_protocol_for_comparison_uses_low_rate_full_cycle_rpt_without_pul():
    protocol = build_protocol_for_cell(
        cell_folder="25T_1C_Expt5_StandardCycle_cell_D",
        n_checkpoints=15,
        cycles_per_checkpoint=78,
        nominal_capacity=5.0,
    )

    assert protocol.rpt_steps == [
        "Rest for 30 minutes",
        "Charge at 0.1C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 0.1C until 2.5 V",
        "Rest for 30 minutes",
        "Charge at 0.3C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 0.3C until 2.5 V",
    ]
    assert all("for 10 seconds" not in step for step in protocol.rpt_steps)
    assert all("for 30 seconds" not in step for step in protocol.rpt_steps)
    assert protocol.rpt_extractors.get("pulse_pairs", []) == []
    assert protocol.rpt_extractors["capacity_step_index"] == 4
    assert protocol.rpt_extractors["low_rate_discharge_step_index"] == 4
    assert protocol.rpt_extractors["low_rate_charge_step_index"] == 1
    assert protocol.rpt_extractors["dcir_reference_discharge_step_index"] == 4
    assert protocol.rpt_extractors["dcir_measure_step_index"] == 9
    assert protocol.rpt_extractors["power_step_index"] == 9
    assert protocol.rpt_extractors["dcir_strategy"] == "two_rate_50pct_soc"
    assert "dcir_pulse_step_index" not in protocol.rpt_extractors
    assert "hppc_pulse_step_index" not in protocol.rpt_extractors


def test_rpt_config_uses_oxford_characterisation_without_pul():
    rpt_path = project_root / "configs" / "rpt_short.json"
    with open(rpt_path, "r") as f:
        rpt_config = json.load(f)

    assert rpt_config["steps"] == [
        "Charge at 1C for 3 hours or until 4.2 V",
        "Discharge at 1C for 3 hours or until 2.7 V",
        "Charge at C/18.5 for 24 hours or until 4.2 V",
        "Discharge at C/18.5 for 24 hours or until 2.7 V",
    ]
    assert rpt_config["extractors"].get("pulse_pairs", []) == []
    assert rpt_config["extractors"]["capacity_step_index"] == 1
    assert rpt_config["extractors"]["low_rate_discharge_step_index"] == 3
    assert rpt_config["extractors"]["low_rate_charge_step_index"] == 2
    assert rpt_config["extractors"]["include_resistance"] is False
    assert "dcir_measure_step_index" not in rpt_config["extractors"]
    assert "power_step_index" not in rpt_config["extractors"]
    assert "fixed_r50_ohm" not in rpt_config["extractors"]
    assert all("for 10 seconds" not in step for step in rpt_config["steps"])
    assert all("for 30 seconds" not in step for step in rpt_config["steps"])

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
        cycles_per_checkpoint=1, # fast test run
        rpt_config=None,
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 0,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )
    
    assert not df_summary.empty
    assert "soh_pct" in df_summary.columns
    assert "lli_pct" in df_summary.columns
    assert "lam_ne_pct" in df_summary.columns
    assert "lam_pe_pct" in df_summary.columns
    assert "r50_ohm" in df_summary.columns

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
