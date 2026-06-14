import pytest
import sys
from pathlib import Path

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from calibration.run_single_comparison import parse_and_decode_args, run_simulation_with_overrides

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
    assert "dcir_ohm" in df_summary.columns

