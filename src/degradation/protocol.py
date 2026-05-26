import sys
from pathlib import Path

# Add external/ to sys.path before importing pybamm
project_root = Path(__file__).resolve().parents[2]
external_path = project_root / "external"
if external_path.exists() and str(external_path) not in sys.path:
    sys.path.insert(0, str(external_path))

import pybamm

def parse_protocol(config):
    if "steps" in config:
        return config["steps"]
    
    c_rate = config.get("charge_c_rate", 1.0)
    max_v = config.get("max_voltage_v", 4.2)
    cutoff_i = config.get("cutoff_current_a", 0.05)
    
    return [
        f"Charge at {c_rate}C until {max_v}V",
        f"Hold at {max_v}V until {cutoff_i}A"
    ]
