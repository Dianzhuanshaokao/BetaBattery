import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data
from calibration.run_sequential_calibration import default_rpt_config_for_condition
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def main():
    parser = argparse.ArgumentParser(description="Run SBI Calibration on experimental data.")
    parser.add_argument(
        "--summary", 
        type=str, 
        default=str(project_root / "data" / "experimental_summary_sample.csv"),
        help="Path to the experimental summary CSV file"
    )
    parser.add_argument(
        "--traces", 
        type=str, 
        default=str(project_root / "data" / "experimental_traces_sample.csv"),
        help="Path to the experimental traces CSV file"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default=str(project_root / "results" / "calibrated_parameters.json"),
        help="Path where the calibrated parameters JSON will be saved"
    )
    parser.add_argument(
        "--simulations", 
        type=int, 
        default=50,
        help="Number of simulations to run for SBI prior training"
    )
    parser.add_argument(
        "--jobs", 
        type=int, 
        default=10,
        help="Number of parallel jobs to run"
    )
    args = parser.parse_args()

    spec_path = project_root / "configs" / "calibration_spec.json"
    
    print("=== SBI Real Data Calibration ===", flush=True)
    print(f"Loading calibration spec: {spec_path}", flush=True)
    print(f"Loading experimental summary: {args.summary}", flush=True)
    print(f"Loading experimental traces: {args.traces}", flush=True)
    
    # 1. Define model and protocol (matching the RPT settings)
    config_path = project_root / "configs" / "degradation_config.json"
    if config_path.exists():
        model_config = DegradationModelConfig.from_config_file(config_path)
    else:
        model_config = DegradationModelConfig(parameter_set="OKane2023")

    import pandas as pd
    sum_df = pd.read_csv(args.summary)
    checkpoints = sorted([int(cp) for cp in sum_df["checkpoint"].unique() if cp > 0])
    
    cp1_row = sum_df[sum_df["checkpoint"] == 1]
    if not cp1_row.empty:
        dyn_cycles = int(cp1_row.iloc[0]["cycle"])
    else:
        dyn_cycles = 10
        
    summary_path = Path(args.summary).resolve()
    path_str = str(summary_path).lower()
    
    protocol_kwargs = {
        "cycles_per_checkpoint": dyn_cycles,
        "n_checkpoints": max(checkpoints)
    }
    
    if "expt1" in path_str:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.3 hours or until 4.2V",
            "Discharge at 0.3C until 2.5V"
        ]
    elif "expt2" in path_str:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.7 hours or until 4.2V"
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C for 0.15 hours or until 4.2V",
            "Discharge at 0.3C for 0.5 hours or until 2.5V"
        ]
    elif "expt3" in path_str:
        protocol_kwargs["pre_ageing_steps"] = [
            "Charge at 1C for 0.85 hours or until 4.2V"
        ]
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Discharge at 0.3C for 0.5 hours or until 2.5V"
        ]
    elif "expt5" in path_str:
        protocol_kwargs["pre_ageing_steps"] = []
        protocol_kwargs["rpt_config"] = default_rpt_config_for_condition(path_str)
        protocol_kwargs["ageing_cycle_steps"] = [
            "Charge at 1C until 4.2V",
            "Hold at 4.2V until C/100",
            "Rest for 30 minutes",
            "Discharge at 0.3C until 2.5V",
            "Rest for 30 minutes",
        ]
        
    protocol = ProtocolConfig(**protocol_kwargs)
    
    # 2. Extract feature vector from experimental data
    print(f"Extracting features for checkpoints: {checkpoints}...", flush=True)
    x_obs = extract_features_from_experimental_data(
        summary_csv_path=args.summary,
        traces_csv_path=args.traces,
        checkpoints=checkpoints,
        window_size=5
    )
    print(f"Extracted feature vector (length={len(x_obs)}):\n{x_obs}", flush=True)
    
    # 3. Instantiate calibrator and run SBI
    print(f"Running SBI calibration with {args.simulations} simulations in parallel (jobs={args.jobs})...", flush=True)
    calibrator = SBICalibrator(
        spec_path=str(spec_path),
        model_config=model_config,
        protocol=protocol
    )
    
    calibrated_params = calibrator.calibrate(
        x_obs=x_obs,
        n_simulations=args.simulations,
        n_jobs=args.jobs
    )
    
    print("\n" + "="*50, flush=True)
    print("SBI CALIBRATION COMPLETE: ESTIMATED PARAMETERS", flush=True)
    print("="*50, flush=True)
    for name, value in calibrated_params.items():
        print(f"  {name}: {value:.6e}", flush=True)
    print("="*50, flush=True)

    # 4. Save results to JSON
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(calibrated_params, f, indent=4)
    print(f"Calibrated parameters saved to: {output_path}", flush=True)

if __name__ == "__main__":
    main()
