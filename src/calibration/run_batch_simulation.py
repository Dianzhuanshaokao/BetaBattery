import json
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
        config_path = project_root / "configs" / "degradation_config.json"
        if config_path.exists():
            model_config = DegradationModelConfig.from_config_file(config_path)
        else:
            model_config = DegradationModelConfig(parameter_set="OKane2023")
        protocol = ProtocolConfig(cycles_per_checkpoint=10, n_checkpoints=20)
        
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
            "diagnosis": None,
            "df_summary": df_summary,
            "df_traces": df_traces,
            "df_features": df_features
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
            "diagnosis": diagnosis,
            "df_summary": None,
            "df_traces": None,
            "df_features": None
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
    print(f"Generated {n_configs} random parameter configurations using {len(spec)} physical parameters.")
    
    # Run in parallel using 10 jobs
    print("Running parallel batch simulations on cluster...", flush=True)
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
            
    # Save detailed report to json (exclude raw dataframe objects for serialization)
    serializable_results = []
    for r in results:
        s_r = r.copy()
        s_r.pop("df_summary")
        s_r.pop("df_traces")
        s_r.pop("df_features")
        serializable_results.append(s_r)
        
    output_path = project_root / "results" / "batch_simulation_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(serializable_results, f, indent=2)
    print(f"\nSaved detailed json report to: {output_path}")
    
    # === PLOTTING SECTIONS ===
    print("\nGenerating merged figures...", flush=True)
    
    fig_discharge, axes_discharge = plt.subplots(2, 5, figsize=(20, 10), sharex=True, sharey=True)
    fig_dqdv, axes_dqdv = plt.subplots(2, 5, figsize=(20, 10), sharex=True, sharey=True)
    
    axes_discharge = axes_discharge.flatten()
    axes_dqdv = axes_dqdv.flatten()
    
    for r in results:
        config_id = r["config_id"]
        status = r["status"]
        df_traces = r["df_traces"]
        df_features = r["df_features"]
        
        ax_d = axes_discharge[config_id]
        ax_q = axes_dqdv[config_id]
        
        if status != "Success":
            ax_d.text(0.5, 0.5, f"Simulation Failed\n{r['diagnosis']}", ha='center', va='center', color='red', fontsize=10)
            ax_q.text(0.5, 0.5, f"Simulation Failed\n{r['diagnosis']}", ha='center', va='center', color='red', fontsize=10)
            continue
            
        # Plot Capacity-Voltage curves
        df_discharge_traces = df_traces[df_traces["trace_role"] == "low_rate_discharge"]
        unique_cps = sorted(df_discharge_traces["checkpoint"].unique())
        colors = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(unique_cps), 1)))
        
        for idx, checkpoint in enumerate(unique_cps):
            df_cp = df_discharge_traces[df_discharge_traces["checkpoint"] == checkpoint]
            if not df_cp.empty:
                ax_d.plot(df_cp["capacity_ah"], df_cp["voltage_v"], label=f"Cycle {checkpoint*10}", color=colors[idx], lw=1.5)
                
        ax_d.set_title(f"Config {config_id}", fontsize=12, fontweight='bold')
        ax_d.grid(True, linestyle="--", alpha=0.5)
        
        # Plot dQ/dV curves
        df_discharge_features = df_features[df_features["trace_role"] == "low_rate_discharge"]
        for idx, checkpoint in enumerate(unique_cps):
            df_cp = df_discharge_features[df_discharge_features["checkpoint"] == checkpoint]
            if not df_cp.empty:
                ax_q.plot(df_cp["voltage_v"], df_cp["dq_dv"], label=f"Cycle {checkpoint*10}", color=colors[idx], lw=1.5)
                
        ax_q.set_title(f"Config {config_id}", fontsize=12, fontweight='bold')
        ax_q.grid(True, linestyle="--", alpha=0.5)
        
    # Label and format Capacity-Voltage figures
    fig_discharge.suptitle("Discharge Capacity vs Voltage Curves (10 Configs, SOH down to 90%)", fontsize=16, fontweight='bold')
    for ax in axes_discharge:
        ax.tick_params(labelsize=10)
    fig_discharge.text(0.5, 0.02, "Discharge Capacity (Ah)", ha="center", fontsize=14, fontweight='bold')
    fig_discharge.text(0.02, 0.5, "Terminal Voltage (V)", va="center", rotation="vertical", fontsize=14, fontweight='bold')
    handles, labels = axes_discharge[0].get_legend_handles_labels()
    if handles:
        fig_discharge.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 0.99), fontsize=10)
    fig_discharge.tight_layout(rect=[0.03, 0.03, 0.95, 0.95])
    
    discharge_img_path = project_root / "results" / "discharge_curves.png"
    fig_discharge.savefig(discharge_img_path, dpi=150)
    print(f"Saved discharge Capacity-Voltage curves to: {discharge_img_path}")
    plt.close(fig_discharge)
    
    # Label and format dQ/dV figures
    fig_dqdv.suptitle("Incremental Capacity (dQ/dV) vs Voltage Curves (10 Configs, SOH down to 90%)", fontsize=16, fontweight='bold')
    for ax in axes_dqdv:
        ax.tick_params(labelsize=10)
    fig_dqdv.text(0.5, 0.02, "Voltage (V)", ha="center", fontsize=14, fontweight='bold')
    fig_dqdv.text(0.02, 0.5, "dQ/dV (Ah/V)", va="center", rotation="vertical", fontsize=14, fontweight='bold')
    handles, labels = axes_dqdv[0].get_legend_handles_labels()
    if handles:
        fig_dqdv.legend(handles, labels, loc='upper right', bbox_to_anchor=(0.99, 0.99), fontsize=10)
    fig_dqdv.tight_layout(rect=[0.03, 0.03, 0.95, 0.95])
    
    dqdv_img_path = project_root / "results" / "dqdv_curves.png"
    fig_dqdv.savefig(dqdv_img_path, dpi=150)
    print(f"Saved dQ/dV curves to: {dqdv_img_path}")
    plt.close(fig_dqdv)

    # Set up degradation metrics plots (2x2 grid)
    fig_deg, axes_deg = plt.subplots(2, 2, figsize=(14, 10))
    axes_deg = axes_deg.flatten()
    
    # 10 colors for the 10 configurations
    config_colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for r in results:
        config_id = r["config_id"]
        status = r["status"]
        df_summary = r["df_summary"]
        
        if status != "Success" or df_summary is None or df_summary.empty:
            continue
            
        cycles = [0] + list(df_summary["cycle"])
        lam_ne = [0.0] + list(df_summary["lam_ne_pct"])
        lam_pe = [0.0] + list(df_summary["lam_pe_pct"])
        lli = [0.0] + list(df_summary["lli_pct"])
        
        first_dcir = df_summary["dcir_ohm"].iloc[0] if not df_summary["dcir_ohm"].empty else 0.0
        dcir = [first_dcir] + list(df_summary["dcir_ohm"])
        
        axes_deg[0].plot(cycles, lam_ne, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        axes_deg[1].plot(cycles, lam_pe, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
        axes_deg[2].plot(cycles, lli, marker='o', label=f"Config {config_id}", color=config_colors[config_id], lw=2)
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
        
    handles, labels = axes_deg[0].get_legend_handles_labels()
    if handles:
        fig_deg.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.01), fontsize=10)
    
    fig_deg.suptitle("RPT Degradation Metrics Evolution over 50 Cycles (10 Configs)", fontsize=16, fontweight='bold')
    fig_deg.tight_layout(rect=[0, 0.06, 1, 0.94])
    
    deg_img_path = project_root / "results" / "rpt_degradation_metrics.png"
    fig_deg.savefig(deg_img_path, dpi=150)
    print(f"Saved degradation metrics plot to: {deg_img_path}")
    plt.close(fig_deg)
    
    print("\n=== Batch simulation & plotting complete! ===", flush=True)

if __name__ == "__main__":
    main()
