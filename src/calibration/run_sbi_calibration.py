import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data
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
    protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
    
    # 2. Extract feature vector from experimental data
    checkpoints = list(range(1, protocol.n_checkpoints + 1))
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
