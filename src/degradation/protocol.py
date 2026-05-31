import sys
from pathlib import Path

# Configure path to allow loading custom local parameter sets (like OKane2023) from external/pybamm
project_root = Path(__file__).resolve().parents[2]
external_param_path = project_root / "external" / "pybamm" / "input" / "parameters" / "lithium_ion"

import pybamm
if external_param_path.exists():
    try:
        import pybamm.input.parameters.lithium_ion
        if str(external_param_path) not in pybamm.input.parameters.lithium_ion.__path__:
            pybamm.input.parameters.lithium_ion.__path__.append(str(external_param_path))
    except Exception:
        pass

def parse_protocol(config):
    if "steps" in config:
        return config["steps"]
    
    if config.get("type") == "MSCC":
        c_rates = config.get("c_rates", [1.5, 1.0, 0.5])
        soc_boundaries = config.get("soc_boundaries", [0.4, 0.7])
        target_soc = config.get("target_soc", 0.8)
        max_voltage = config.get("max_voltage_v", 4.2)
        cutoff = config.get("cutoff_current", "C/100")
        discharge_c_rate = config.get("discharge_c_rate", 1.0)
        min_voltage = config.get("min_voltage_v", 2.5)
        
        assert len(c_rates) == len(soc_boundaries) + 1, "Number of C-rates must match number of stages (len(soc_boundaries) + 1)"
        
        soc_points = [0.0] + list(soc_boundaries) + [target_soc]
        steps = []
        # Discharge step first
        steps.append(f"Discharge at {discharge_c_rate}C until {min_voltage}V")
        
        # MSCC charging steps
        for i in range(len(c_rates)):
            c_rate = c_rates[i]
            delta_soc = soc_points[i+1] - soc_points[i]
            duration_hours = delta_soc / c_rate
            steps.append(f"Charge at {c_rate}C for {duration_hours:.6f} hours or until {max_voltage}V")
            
        if isinstance(cutoff, (int, float)):
            cutoff_str = f"{cutoff}A"
        else:
            cutoff_str = str(cutoff)
        steps.append(f"Hold at {max_voltage}V until {cutoff_str}")
        
        return steps
    
    c_rate = config.get("charge_c_rate", 1.0)
    max_v = config.get("max_voltage_v", 4.2)
    cutoff_i = config.get("cutoff_current_a", 0.05)
    
    return [
        f"Charge at {c_rate}C until {max_v}V",
        f"Hold at {max_v}V until {cutoff_i}A"
    ]
