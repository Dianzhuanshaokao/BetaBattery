import pytest
import numpy as np
from calibration.sbi_engine import SBICalibrator
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def test_sbi_calibration():
    spec_path = "configs/calibration_spec.json"
    
    # Coarse grid and short cycles for fast SBI test run (<15 seconds)
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 5, "r_p": 5}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
            "Rest for 1 second",
            "Charge at 0.1C for 1 second",
            "Hold at 4.2 V until C/100",
            "Rest for 1 second",
            "Discharge at 1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 5,
            "dcir_pulse_step_index": 6,
            "hppc_pulse_step_index": 6,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 3,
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
    
    assert "sei_solvent_diffusivity" in calibrated_params
    assert "plating_rate_constant" in calibrated_params
    assert "negative_lam_rate" in calibrated_params
    assert "negative_critical_stress" in calibrated_params
    
    # Check that diffusivity is within physical bounds or correct scale
    assert calibrated_params["sei_solvent_diffusivity"] > 0
