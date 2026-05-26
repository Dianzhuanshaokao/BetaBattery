import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from joblib import Parallel, delayed

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from degradation.simulator import CoupledDegradationSimulator, DegradationModelConfig, ProtocolConfig

def run_simulation(config_id, theta_raw, spec):
    # Decode theta to parameter overrides
    parameter_overrides = {}
    for param_spec, raw in zip(spec, theta_raw):
        transform = param_spec.get("transform", "linear")
        if transform == "log10":
            val = 10 ** float(raw)
        else:
            val = float(raw)
        for target in param_spec.get("targets", []):
            parameter_overrides[target] = val
            
    try:
        model_config = DegradationModelConfig(parameter_set="OKane2023")
        protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=5)
        simulator = CoupledDegradationSimulator(model_config, protocol)
        df_summary, df_traces, df_features = simulator.run(parameter_overrides=parameter_overrides)
        return config_id, df_summary, df_traces, df_features, "Success"
    except Exception as e:
        return config_id, None, None, None, f"Failed: {str(e)}"

def main():
    spec_path = project_root / "configs" / "calibration_spec.json"
    with open(spec_path, "r") as f:
        spec = json.load(f)
        
    np.random.seed(42)
    n_configs = 10
    theta_samples = []
    for s in spec:
        low, high = s["bounds"]
        samples = np.random.uniform(low, high, size=n_configs)
        theta_samples.append(samples)
    
    theta_matrix = np.array(theta_samples).T
    
    print("Running simulations on c11 CPU node...", flush=True)
    results = Parallel(n_jobs=10)(
        delayed(run_simulation)(i, theta_matrix[i], spec)
        for i in range(n_configs)
    )
    
    print("Generating plots...", flush=True)
    # Set up plots
    fig_discharge, axes_discharge = plt.subplots(2, 5, figsize=(20, 10), sharex=True, sharey=True)
    fig_dqdv, axes_dqdv = plt.subplots(2, 5, figsize=(20, 10), sharex=True, sharey=True)
    
    axes_discharge = axes_discharge.flatten()
    axes_dqdv = axes_dqdv.flatten()
    
    # 5 colors for 5 checkpoints (Cycles 10, 20, 30, 40, 50)
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, 5))
    
    for config_id, df_summary, df_traces, df_features, status in results:
        ax_d = axes_discharge[config_id]
        ax_q = axes_dqdv[config_id]
        
        if status != "Success":
            ax_d.text(0.5, 0.5, f"Simulation Failed\n{status}", ha='center', va='center', color='red')
            ax_q.text(0.5, 0.5, f"Simulation Failed\n{status}", ha='center', va='center', color='red')
            continue
            
        # Plot Capacity-Voltage curves
        df_discharge_traces = df_traces[df_traces["trace_role"] == "low_rate_discharge"]
        for checkpoint in range(1, 6):
            df_cp = df_discharge_traces[df_discharge_traces["checkpoint"] == checkpoint]
            if not df_cp.empty:
                # Capacity is plotted on X-axis, Voltage on Y-axis
                ax_d.plot(df_cp["capacity_ah"], df_cp["voltage_v"], label=f"Cycle {checkpoint*10}", color=colors[checkpoint-1], lw=1.5)
                
        ax_d.set_title(f"Config {config_id}", fontsize=12, fontweight='bold')
        ax_d.grid(True, linestyle="--", alpha=0.5)
        
        # Plot dQ/dV curves
        df_discharge_features = df_features[df_features["trace_role"] == "low_rate_discharge"]
        for checkpoint in range(1, 6):
            df_cp = df_discharge_features[df_discharge_features["checkpoint"] == checkpoint]
            if not df_cp.empty:
                # Voltage on X-axis, dQ/dV on Y-axis
                ax_q.plot(df_cp["voltage_v"], df_cp["dq_dv"], label=f"Cycle {checkpoint*10}", color=colors[checkpoint-1], lw=1.5)
                
        ax_q.set_title(f"Config {config_id}", fontsize=12, fontweight='bold')
        ax_q.grid(True, linestyle="--", alpha=0.5)
        
    # Label and format Capacity-Voltage figures
    fig_discharge.suptitle("Discharge Capacity vs Voltage Curves (10 Configs, 50 Cycles)", fontsize=16, fontweight='bold')
    for ax in axes_discharge:
        ax.tick_params(labelsize=10)
    fig_discharge.text(0.5, 0.02, "Discharge Capacity (Ah)", ha="center", fontsize=14, fontweight='bold')
    fig_discharge.text(0.02, 0.5, "Terminal Voltage (V)", va="center", rotation="vertical", fontsize=14, fontweight='bold')
    handles, labels = axes_discharge[0].get_legend_handles_labels()
    fig_discharge.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 0.99), fontsize=10)
    fig_discharge.tight_layout(rect=[0.03, 0.03, 0.95, 0.95])
    
    discharge_img_path = project_root / "results" / "discharge_curves.png"
    fig_discharge.savefig(discharge_img_path, dpi=150)
    print(f"Saved discharge Capacity-Voltage curves to: {discharge_img_path}")
    
    # Label and format dQ/dV figures
    fig_dqdv.suptitle("Incremental Capacity (dQ/dV) vs Voltage Curves (10 Configs, 50 Cycles)", fontsize=16, fontweight='bold')
    for ax in axes_dqdv:
        ax.tick_params(labelsize=10)
    fig_dqdv.text(0.5, 0.02, "Voltage (V)", ha="center", fontsize=14, fontweight='bold')
    fig_dqdv.text(0.02, 0.5, "dQ/dV (Ah/V)", va="center", rotation="vertical", fontsize=14, fontweight='bold')
    handles, labels = axes_dqdv[0].get_legend_handles_labels()
    fig_dqdv.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 0.99), fontsize=10)
    fig_dqdv.tight_layout(rect=[0.03, 0.03, 0.95, 0.95])
    
    dqdv_img_path = project_root / "results" / "dqdv_curves.png"
    fig_dqdv.savefig(dqdv_img_path, dpi=150)
    print(f"Saved dQ/dV curves to: {dqdv_img_path}")

    # Set up degradation metrics plots (2x2 grid)
    fig_deg, axes_deg = plt.subplots(2, 2, figsize=(14, 10))
    axes_deg = axes_deg.flatten()
    
    # 10 colors for the 10 configurations
    config_colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for config_id, df_summary, df_traces, df_features, status in results:
        if status != "Success" or df_summary is None or df_summary.empty:
            continue
            
        # Add cycle 0 starting point (0 degradation, initial nominal values)
        # Note: self.protocol.cycles_per_checkpoint is 10
        cycles = [0] + list(df_summary["cycle"])
        
        # Extract metrics
        lam_ne = [0.0] + list(df_summary["lam_ne_pct"])
        lam_pe = [0.0] + list(df_summary["lam_pe_pct"])
        lli = [0.0] + list(df_summary["lli_pct"])
        
        # For dcir_ohm, since cycle 0 might not have measured dcir, we copy the first checkpoint's DCIR as reference
        first_dcir = df_summary["dcir_ohm"].iloc[0] if not df_summary["dcir_ohm"].empty else 0.0
        dcir = [first_dcir] + list(df_summary["dcir_ohm"])
        
        # Subplot 0: LAM_NE
        axes_deg[0].plot(cycles, lam_ne, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        # Subplot 1: LAM_PE
        axes_deg[1].plot(cycles, lam_pe, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        # Subplot 2: LLI
        axes_deg[2].plot(cycles, lli, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        # Subplot 3: DCIR (Ohm)
        axes_deg[3].plot(cycles, dcir, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        
    axes_deg[0].set_title("Loss of Active Material in Negative Electrode (LAM_NE)", fontsize=12, fontweight='bold')
    axes_deg[0].set_ylabel("LAM_NE (%)", fontsize=11)
    axes_deg[1].set_title("Loss of Active Material in Positive Electrode (LAM_PE)", fontsize=12, fontweight='bold')
    axes_deg[1].set_ylabel("LAM_PE (%)", fontsize=11)
    axes_deg[2].set_title("Loss of Lithium Inventory (LLI)", fontsize=12, fontweight='bold')
    axes_deg[2].set_ylabel("LLI (%)", fontsize=11)
    axes_deg[3].set_title("Ohmic Resistance (DCIR)", fontsize=12, fontweight='bold')
    axes_deg[3].set_ylabel("DCIR (Ohm)", fontsize=11)
    
    for ax in axes_deg:
        ax.set_xlabel("Cycles", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)
        
    # Unified legend for the 4 subplots
    handles, labels = axes_deg[0].get_legend_handles_labels()
    fig_deg.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.01), fontsize=10)
    
    fig_deg.suptitle("RPT Degradation Metrics Evolution over 50 Cycles (10 Configs)", fontsize=16, fontweight='bold')
    fig_deg.tight_layout(rect=[0, 0.06, 1, 0.94])
    
    deg_img_path = project_root / "results" / "rpt_degradation_metrics.png"
    fig_deg.savefig(deg_img_path, dpi=150)
    print(f"Saved degradation metrics plot to: {deg_img_path}")

if __name__ == "__main__":
    main()
