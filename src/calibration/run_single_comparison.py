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

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig
import pandas as pd
from calibration.run_sequential_calibration import (
    build_checkpoint_throughput_targets,
    estimated_total_throughput_per_cycle,
    detect_nominal_capacity_ah
)

def run_simulation_with_overrides(overrides, cell_folder, n_checkpoints=15, cycles_per_checkpoint=78, rpt_config="short", rpt_steps=None, rpt_extractors=None):
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        
    nominal_capacity = detect_nominal_capacity_ah(cell_folder)
    
    # Get temperature from folder name or default
    temp = 25.0
    try:
        if "T_" in cell_folder:
            temp = float(cell_folder.split("_")[0].replace("T", ""))
    except Exception:
        pass
        
    model_config.parameter_updates["Nominal cell capacity [A.h]"] = nominal_capacity
    model_config.parameter_updates["Ambient temperature [K]"] = temp + 273.15
    model_config.parameter_updates["Initial temperature [K]"] = temp + 273.15
    model_config.early_stopping_soh_threshold = 30.0
    
    # Try loading experimental data for throughput alignment
    cell_dir = project_root / "data" / "LG_M50T" / "cleaned" / cell_folder
    summary_path = cell_dir / "summary.csv"
    
    throughput_targets = {}
    if summary_path.exists():
        sum_df = pd.read_csv(summary_path)
        throughput_targets = build_checkpoint_throughput_targets(sum_df, cell_folder, nominal_capacity)
        
    protocol_kwargs = {
        "cycles_per_checkpoint": cycles_per_checkpoint,
        "n_checkpoints": n_checkpoints,
        "checkpoint_throughput_targets_ah": throughput_targets,
        "estimated_throughput_per_ageing_cycle_ah": estimated_total_throughput_per_cycle(cell_folder, nominal_capacity),
        "rpt_config": rpt_config
    }
    if rpt_steps is not None:
        protocol_kwargs["rpt_steps"] = rpt_steps
    if rpt_extractors is not None:
        protocol_kwargs["rpt_extractors"] = rpt_extractors
        
    protocol = ProtocolConfig(**protocol_kwargs)
    
    # Force coarse grid in tests to be fast
    if cycles_per_checkpoint == 1:
        model_config.var_pts = {"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
        
    simulator = CoupledDegradationSimulator(model_config, protocol)
    df_summary, df_traces, df_features = simulator.run(parameter_overrides=overrides)
    return df_summary, df_traces, df_features

if __name__ == "__main__":
    parse_and_decode_args()

