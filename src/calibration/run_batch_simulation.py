import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from joblib import Parallel, delayed

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig, diagnose_solver_failure

def run_single_config(config_id, theta_raw, spec):
    # 1. Decode theta to parameter overrides
    parameter_overrides = {}
    for param_spec, raw in zip(spec, theta_raw):
        transform = param_spec.get("transform", "linear")
        if transform == "log10":
            val = 10 ** float(raw)
        else:
            val = float(raw)
        for target in param_spec.get("targets", []):
            parameter_overrides[target] = val
            
    # 2. Run simulator
    try:
        # We use default configurations with O'Kane parameter set
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        protocol = ProtocolConfig()
        
        simulator = CoupledDegradationSimulator(model_config, protocol)
        df_summary, df_traces, df_features = simulator.run(parameter_overrides=parameter_overrides)
        
        # Successful run details
        if not df_summary.empty:
            final_row = df_summary.iloc[-1]
            final_soh = float(final_row.get("soh_pct", 100.0))
            final_dcir = float(final_row.get("dcir_ohm", 0.0))
        else:
            final_soh = 100.0
            final_dcir = 0.0

        return {
            "config_id": config_id,
            "parameters_raw": {s["name"]: float(r) for s, r in zip(spec, theta_raw)},
            "parameters_decoded": parameter_overrides,
            "status": "Success",
            "checkpoints_completed": len(df_summary),
            "final_soh_pct": final_soh,
            "final_dcir_ohm": final_dcir,
            "error_msg": None,
            "diagnosis": None
        }
    except Exception as e:
        diagnosis = diagnose_solver_failure(e)
        return {
            "config_id": config_id,
            "parameters_raw": {s["name"]: float(r) for s, r in zip(spec, theta_raw)},
            "parameters_decoded": parameter_overrides,
            "status": "Failed",
            "checkpoints_completed": 0,
            "final_soh_pct": None,
            "final_dcir_ohm": None,
            "error_msg": str(e),
            "diagnosis": diagnosis
        }

def main():
    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        spec = json.load(f)
        
    # Generate 10 reproducible configurations from the bounds
    np.random.seed(42)
    torch.manual_seed(42)
    
    n_configs = 10
    theta_samples = []
    for s in spec:
        low, high = s["bounds"]
        samples = np.random.uniform(low, high, size=n_configs)
        theta_samples.append(samples)
    
    # Transpose to shape (10, num_params)
    theta_matrix = np.array(theta_samples).T
    
    print(f"Loaded calibration spec from: {spec_path}")
    print(f"Generated {n_configs} random parameter configurations.")
    
    # Run in parallel using 10 jobs
    print("Running parallel batch simulations on c11 node...", flush=True)
    results = Parallel(n_jobs=10)(
        delayed(run_single_config)(i, theta_matrix[i], spec)
        for i in range(n_configs)
    )
    
    # Print summary to stdout
    success_count = sum(1 for r in results if r["status"] == "Success")
    failed_count = n_configs - success_count
    print("\n" + "="*50)
    print(f"Batch Simulation Run Complete: {success_count} Successes, {failed_count} Failures")
    print("="*50)
    
    for r in results:
        print(f"\nConfig {r['config_id']}: {r['status']}")
        print(f"  Raw parameters: {r['parameters_raw']}")
        if r['status'] == "Success":
            print(f"  Checkpoints Completed: {r['checkpoints_completed']}")
            print(f"  Final SOH: {r['final_soh_pct']:.2f}%")
            print(f"  Final DCIR: {r['final_dcir_ohm']:.6f} Ohm")
        else:
            print(f"  Non-convergence Diagnosis: {r['diagnosis']}")
            print(f"  Error Detail: {r['error_msg']}")
            
    # Save detailed report to json
    output_path = project_root / "results" / "batch_simulation_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nSaved detailed json report to: {output_path}")

if __name__ == "__main__":
    main()
