import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
if str(project_root / "src") not in sys.path:
    sys.path.insert(0, str(project_root / "src"))

def load_calibration_spec():
    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        return json.load(f)

def parse_and_decode_args(argv=None):
    spec = load_calibration_spec()
    parser = argparse.ArgumentParser(description="Run single simulation with custom parameters.")
    
    # Dynamically add arguments from spec
    for p in spec:
        name = p["name"]
        bounds = p["bounds"]
        transform = p.get("transform", "linear")
        parser.add_argument(f"--{name}", type=float, help=f"{p.get('literature_label', name)} (transform: {transform}, bounds: {bounds})")
        
    parser.add_argument("--cell-folder", type=str, default="25T_1C_Expt5_StandardCycle_cell_D")
    parser.add_argument("--output-plot", type=str, default="results/simulation_comparison.png")
    parser.add_argument("--n-checkpoints", type=int, default=15)
    
    args = parser.parse_args(argv)
    
    # Decode parameters to pybamm names
    parameter_overrides = {}
    args_dict = vars(args)
    for p in spec:
        name = p["name"]
        val_raw = args_dict.get(name)
        if val_raw is not None:
            transform = p.get("transform", "linear")
            if transform == "log10":
                val = 10 ** float(val_raw)
            else:
                val = float(val_raw)
            for target in p.get("targets", []):
                parameter_overrides[target] = val
                
    return parameter_overrides

if __name__ == "__main__":
    parse_and_decode_args()
