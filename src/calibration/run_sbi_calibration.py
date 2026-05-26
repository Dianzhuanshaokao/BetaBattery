import sys
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from calibration.sbi_engine import SBICalibrator, extract_features_from_experimental_data
from degradation.simulator import DegradationModelConfig, ProtocolConfig

def main():
    spec_path = project_root / "configs" / "calibration_spec.json"
    summary_csv = project_root / "data" / "experimental_summary_sample.csv"
    traces_csv = project_root / "data" / "experimental_traces_sample.csv"
    
    print("=== SBI Real Data Calibration ===", flush=True)
    print(f"Loading calibration spec: {spec_path}", flush=True)
    print(f"Loading experimental summary: {summary_csv}", flush=True)
    print(f"Loading experimental traces: {traces_csv}", flush=True)
    
    # 1. Define model and protocol (matching the RPT settings)
    model_config = DegradationModelConfig(parameter_set="OKane2023")
    protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
    
    # 2. Extract feature vector from experimental data
    checkpoints = list(range(1, protocol.n_checkpoints + 1))
    print(f"Extracting features for checkpoints: {checkpoints}...", flush=True)
    x_obs = extract_features_from_experimental_data(
        summary_csv_path=str(summary_csv),
        traces_csv_path=str(traces_csv),
        checkpoints=checkpoints,
        window_size=5
    )
    print(f"Extracted feature vector (length={len(x_obs)}):\n{x_obs}", flush=True)
    
    # 3. Instantiate calibrator and run SBI
    # We use 50 simulations as a quick demonstration.
    # For high-fidelity production runs, use 1000 to 5000 simulations.
    n_simulations = 50
    print(f"Running SBI calibration with {n_simulations} simulations in parallel...", flush=True)
    calibrator = SBICalibrator(
        spec_path=str(spec_path),
        model_config=model_config,
        protocol=protocol
    )
    
    calibrated_params = calibrator.calibrate(
        x_obs=x_obs,
        n_simulations=n_simulations,
        n_jobs=10
    )
    
    print("\n" + "="*50, flush=True)
    print("SBI CALIBRATION COMPLETE: ESTIMATED PARAMETERS", flush=True)
    print("="*50, flush=True)
    for name, value in calibrated_params.items():
        print(f"  {name}: {value:.6e}", flush=True)
    print("="*50, flush=True)

if __name__ == "__main__":
    main()
