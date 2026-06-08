import pytest
import numpy as np
import pandas as pd
from calibration.sbi_engine import SBICalibrator, extract_simulation_features
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def test_sbi_calibration():
    spec_path = "configs/calibration_spec.json"
    
    # Coarse grid and short cycles for fast SBI test run (<15 seconds)
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 1,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )
    
    calibrator = SBICalibrator(
        spec_path=spec_path,
        model_config=model_cfg,
        protocol=protocol_cfg
    )
    
    # Run calibration with 5 simulations in parallel (needs at least 5 to avoid N_train = 1 std nan)
    calibrated_params = calibrator.calibrate(x_obs=None, n_simulations=5, n_jobs=2)
    
    assert "sei_lithium_diffusivity" in calibrated_params
    assert "plating_rate_constant" in calibrated_params
    assert "negative_lam_rate" in calibrated_params
    assert "negative_critical_stress" in calibrated_params
    assert "positive_critical_stress" in calibrated_params
    
    # Check that diffusivity is within physical bounds or correct scale
    assert calibrated_params["sei_lithium_diffusivity"] > 0


def test_extract_simulation_features_filters_missing_checkpoint_for_training():
    sim_summary = pd.DataFrame(
        [
            {
                "checkpoint": 1,
                "soh_pct": 95.0,
                "dcir_ohm": 0.03,
                "lli_pct": 2.0,
                "lam_ne_pct": 3.0,
                "lam_pe_pct": 1.0,
            }
        ]
    )
    sim_trace = pd.DataFrame()

    assert extract_simulation_features(
        sim_summary=sim_summary,
        sim_trace=sim_trace,
        checkpoints=[1, 2],
        penalize_missing_checkpoints=False,
    ) is None

    penalized = extract_simulation_features(
        sim_summary=sim_summary,
        sim_trace=sim_trace,
        checkpoints=[1, 2],
        penalize_missing_checkpoints=True,
    )

    assert penalized is not None
    assert penalized.shape == (16,)
    assert penalized[8:16].tolist() == [0.0, 1.0, 100.0, 100.0, 100.0, 2.5, -100.0, 0.0]


def test_extract_simulation_features_anchors_checkpoint_zero_when_missing():
    features = extract_simulation_features(
        sim_summary=pd.DataFrame(),
        sim_trace=pd.DataFrame(),
        checkpoints=[0],
        penalize_missing_checkpoints=False,
    )

    assert features is not None
    assert features.tolist() == [100.0, 0.015, 0.0, 0.0, 0.0, 2.5, 0.0, 0.0]
