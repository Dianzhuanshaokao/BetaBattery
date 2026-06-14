import pytest
import sys
from pathlib import Path

# Ensure project root and src/ are in sys.path
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root / "src"))

from calibration.run_single_comparison import parse_and_decode_args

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
