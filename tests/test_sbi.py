import pytest
import numpy as np
from calibration.sbi_engine import SBICalibrator

def test_sbi_calibration():
    # Setup mock calibration targets
    spec_path = "configs/calibration_spec.json"
    calibrator = SBICalibrator(spec_path=spec_path)
    
    # Generate mock observed features: [capacity_cycle_0, capacity_cycle_1]
    x_obs = np.array([4.8, 4.7])
    
    # Run calibration
    calibrated_params = calibrator.calibrate(x_obs, num_samples=10)
    assert "sei_solvent_diffusivity" in calibrated_params
    assert "sei_reaction_rate" in calibrated_params
    assert calibrated_params["sei_solvent_diffusivity"] < 0
