import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig

def main():
    print("Running a single nominal simulation to generate sample experimental data...", flush=True)
    # Use default model and protocol
    model_config = DegradationModelConfig(parameter_set="OKane2023")
    protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
    simulator = CoupledDegradationSimulator(model_config, protocol)
    
    # Run with empty overrides (nominal parameters)
    df_summary, df_traces, df_features = simulator.run()
    
    # Ensure data directory exists
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    
    np.random.seed(42)
    
    # 1. Save experimental summary sample
    # Columns needed: checkpoint, cycle, soh_pct, dcir_ohm
    summary_cols = ["checkpoint", "cycle", "soh_pct", "dcir_ohm"]
    df_summary_sample = df_summary[summary_cols].copy()
    
    # Add minor noise to represent experimental variation
    df_summary_sample["soh_pct"] = df_summary_sample["soh_pct"] + np.random.normal(0, 0.05, len(df_summary_sample))
    df_summary_sample["dcir_ohm"] = df_summary_sample["dcir_ohm"] + np.random.normal(0, 0.0001, len(df_summary_sample))
    
    summary_path = data_dir / "experimental_summary_sample.csv"
    df_summary_sample.to_csv(summary_path, index=False)
    print(f"Saved summary sample to: {summary_path}", flush=True)
    
    # 2. Save experimental traces sample
    # Columns needed: checkpoint, trace_role, time_s, current_a, voltage_v, capacity_ah for low_rate_discharge
    df_discharge_traces = df_traces[df_traces["trace_role"] == "low_rate_discharge"].copy()
    trace_cols = ["checkpoint", "trace_role", "time_s", "current_a", "voltage_v", "capacity_ah"]
    df_trace_sample = df_discharge_traces[trace_cols].copy()
    
    # Add minor measurement noise (e.g. 2mV voltage noise, 1mAh capacity noise)
    df_trace_sample["voltage_v"] = df_trace_sample["voltage_v"] + np.random.normal(0, 0.002, len(df_trace_sample))
    df_trace_sample["capacity_ah"] = df_trace_sample["capacity_ah"] + np.random.normal(0, 0.001, len(df_trace_sample))
    
    traces_path = data_dir / "experimental_traces_sample.csv"
    df_trace_sample.to_csv(traces_path, index=False)
    print(f"Saved traces sample to: {traces_path}", flush=True)

if __name__ == "__main__":
    main()
