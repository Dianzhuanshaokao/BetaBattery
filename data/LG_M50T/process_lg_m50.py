import os
import re
import pandas as pd
import numpy as np
from pathlib import Path

# Paths
workspace_dir = Path(__file__).resolve().parents[2]
data_dir = Path(os.getenv("BETABATTERY_DATA_DIR", workspace_dir / "data"))
lg_dir = data_dir / "LG_M50T"
cleaned_dir = lg_dir / "cleaned"
os.makedirs(cleaned_dir, exist_ok=True)


def downsample_to_30s(df_step, time_col):
    df_step = df_step.sort_values(time_col).copy()
    times = df_step[time_col].to_numpy()
    start_time = times[0]
    elapsed_times = times - start_time
    
    # Target times: 0, 30, 60, ...
    max_elapsed = elapsed_times[-1]
    target_times = np.arange(0, max_elapsed + 1e-3, 30.0)
    
    indices = []
    for t in target_times:
        idx = np.searchsorted(elapsed_times, t)
        if idx >= len(elapsed_times):
            idx = len(elapsed_times) - 1
        elif idx > 0:
            if abs(elapsed_times[idx] - t) > abs(elapsed_times[idx - 1] - t):
                idx = idx - 1
        indices.append(idx)
    
    unique_indices = []
    seen = set()
    for idx in indices:
        if idx not in seen:
            unique_indices.append(idx)
            seen.add(idx)
            
    df_resampled = df_step.iloc[unique_indices].copy()
    df_resampled['time_s'] = elapsed_times[unique_indices]
    return df_resampled

def process_cell(expt_dir: Path, summary_file: Path):
    # Parse cell info from filename
    # Example filename: "Expt 1 - cell A (10degC) - Processed Data.csv"
    filename = summary_file.name
    match = re.search(r"cell\s+([A-Z])\s*\(([^)]+)\)", filename, re.IGNORECASE)
    if not match:
        print(f"Could not parse cell name/temp from filename: {filename}")
        return
        
    cell_id = match.group(1).upper()
    temp_str = match.group(2)
    # Extract numeric temperature
    temp_match = re.search(r"(\d+)", temp_str)
    temp_num = int(temp_match.group(1)) if temp_match else 25
    
    expt_name = expt_dir.name.split("-")[0].strip().replace(" ", "_")
    cell_folder_name = f"{temp_num}T_1C_{expt_name}_cell_{cell_id}"
    cell_output_dir = cleaned_dir / cell_folder_name


    
    print(f"\nProcessing {expt_dir.name} - Cell {cell_id} ({temp_str})")
    
    # Load summary CSV
    sum_df = pd.read_csv(summary_file)
    sum_df.columns = [c.strip() for c in sum_df.columns]
    
    # Check if necessary columns are present
    required_cols = ["Ageing Sets", "Ageing Cycles", "SoH", "0.1s Resistance [Ohms]"]
    missing = [c for c in required_cols if c not in sum_df.columns]
    if missing:
        print(f"  [ERROR] Summary file missing columns: {missing}")
        return

    charge_throughput_col = next(
        (col for col in ["Charge Throughput [A h]", "Cumulative Charge Throughput [A h]"] if col in sum_df.columns),
        None,
    )
    discharge_throughput_col = next(
        (col for col in ["Discharge Throughput [A h]", "Cumulative Discharge Throughput [A h]"] if col in sum_df.columns),
        None,
    )
    total_throughput_col = next(
        (col for col in ["Throughput Capacity [A h]", "Cumulative Throughput [A h]"] if col in sum_df.columns),
        None,
    )
    if total_throughput_col:
        throughput_ah = sum_df[total_throughput_col].astype(float)
    elif charge_throughput_col and discharge_throughput_col:
        throughput_ah = sum_df[charge_throughput_col].astype(float) + sum_df[discharge_throughput_col].astype(float)
    elif charge_throughput_col:
        throughput_ah = sum_df[charge_throughput_col].astype(float)
    else:
        throughput_ah = np.nan
        
    # Build clean summary
    # map "Ageing Sets" to checkpoint, "Ageing Cycles" to cycle, SoH to soh_pct, 0.1s Resistance [Ohms] to dcir_ohm
    clean_sum = pd.DataFrame({
        "checkpoint": sum_df["Ageing Sets"].astype(int),
        "cycle": sum_df["Ageing Cycles"].astype(int),
        "throughput_ah": throughput_ah,
        "soh_pct": sum_df["SoH"].astype(float) * 100.0,
        "dcir_ohm": sum_df["0.1s Resistance [Ohms]"].astype(float),
        "lli_pct": (sum_df["LLI"].astype(float) * 100.0) if "LLI" in sum_df.columns else 0.0,
        "lam_ne_pct": (sum_df["LAM NE_tot"].astype(float) * 100.0) if "LAM NE_tot" in sum_df.columns else 0.0,
        "lam_pe_pct": (sum_df["LAM PE"].astype(float) * 100.0) if "LAM PE" in sum_df.columns else 0.0
    })
    
    # Handle NaN in columns by linear interpolation
    for col in ["dcir_ohm", "lli_pct", "lam_ne_pct", "lam_pe_pct"]:
        if col in clean_sum.columns and clean_sum[col].isnull().any():
            print(f"  Found missing values in {col}. Interpolating...")
            clean_sum[col] = clean_sum[col].interpolate(limit_direction="both")
            if clean_sum[col].isnull().any():
                default_val = 0.025 if col == "dcir_ohm" else 0.0
                clean_sum[col] = clean_sum[col].fillna(default_val)
            
    # Timeseries directory
    candidates = [
        f"cell {cell_id}",
        f"cell {cell_id.lower()}",
        f"Cell {cell_id}",
        f"Cell {cell_id.lower()}"
    ]
    ts_dir = None
    for candidate in candidates:
        candidate_dir = expt_dir / "Processed Timeseries Data" / "0.1C Voltage Curves" / candidate
        if candidate_dir.exists():
            ts_dir = candidate_dir
            break
            
    if ts_dir is None:
        print(f"  [WARNING] Timeseries directory not found for cell {cell_id}")
        return
            
    print(f"  Found timeseries directory: {ts_dir.relative_to(workspace_dir)}")
    
    # Process traces for each checkpoint
    all_traces = []
    for idx, row in clean_sum.iterrows():
        cp = int(row["checkpoint"])
        
        # Search for the discharge file for this checkpoint using regex to match RPT{cp} exactly
        matching_files = []
        for f in ts_dir.glob("*.csv"):
            name = f.name
            match = re.search(r"RPT(\d+)", name, re.IGNORECASE)
            if match and int(match.group(1)) == cp:
                if "discharge" in name.lower():
                    matching_files.append(f)
                    
        if not matching_files:
            print(f"  [WARNING] No OCV discharge file found for checkpoint {cp} (RPT {cp})")
            continue
            
        trace_file = matching_files[0]
        
        # Load trace CSV
        try:
            trace_df = pd.read_csv(trace_file)
        except Exception as e:
            print(f"  [ERROR] Failed to read trace file {trace_file.name}: {e}")
            continue
            
        trace_df.columns = [c.strip() for c in trace_df.columns]
        
        # Verify required columns: Time (s), Voltage (V), Current (mA), Charge (mA.h)
        col_map = {
            "time": ["Time (s)", "Test_Time(s)", "time"],
            "voltage": ["Voltage (V)", "Voltage(V)", "voltage"],
            "current": ["Current (mA)", "Current(A)", "Current(mA)", "current"],
            "charge": ["Charge (mA.h)", "Charge(A.h)", "capacity", "Charge (mA h)", "charge"]
        }
        
        found_cols = {}
        for key, possible_names in col_map.items():
            for name in possible_names:
                if name in trace_df.columns:
                    found_cols[key] = name
                    break
                    
        if len(found_cols) < 4:
            print(f"  [ERROR] Missing columns in trace {trace_file.name}. Found: {found_cols}")
            continue
            
        # Extract variables
        t_col = found_cols["time"]
        v_col = found_cols["voltage"]
        c_col = found_cols["current"]
        q_col = found_cols["charge"]
        
        # Convert and clean
        df_clean = pd.DataFrame()
        df_clean["raw_time"] = trace_df[t_col].astype(float)
        df_clean["voltage_v"] = trace_df[v_col].astype(float)
        
        # Current conversion
        currents = trace_df[c_col].astype(float)
        if "mA" in c_col or c_col == "Current (mA)":
            df_clean["current_a"] = currents / 1000.0
        else:
            df_clean["current_a"] = currents
            
        # Capacity conversion
        charges = trace_df[q_col].astype(float)
        if "mA" in q_col or "mA.h" in q_col or "mA h" in q_col:
            df_clean["capacity_ah"] = charges / 1000.0
        else:
            df_clean["capacity_ah"] = charges
            
        # Downsample
        df_resampled = downsample_to_30s(df_clean, "raw_time")
        
        # Format for output
        df_out = pd.DataFrame({
            "checkpoint": cp,
            "trace_role": "low_rate_discharge",
            "time_s": df_resampled["time_s"],
            "current_a": df_resampled["current_a"],
            "voltage_v": df_resampled["voltage_v"],
            "capacity_ah": df_resampled["capacity_ah"]
        })
        
        all_traces.append(df_out)
        
    if not all_traces:
        print(f"  [ERROR] No traces successfully processed for cell {cell_id}!")
        return
        
    # Concatenate all traces
    final_traces_df = pd.concat(all_traces, ignore_index=True)
    
    # Save output
    os.makedirs(cell_output_dir, exist_ok=True)
    clean_sum.to_csv(cell_output_dir / "summary.csv", index=False)
    final_traces_df.to_csv(cell_output_dir / "traces.csv", index=False)
    print(f"  Successfully saved cleaned data to {cell_output_dir.relative_to(workspace_dir)}:")
    print(f"    - summary.csv: {len(clean_sum)} rows")
    print(f"    - traces.csv: {len(final_traces_df)} rows")

def main():
    print("Starting LG M50T dataset preprocessing...")
    # Find all Expt directories
    expt_dirs = [d for d in lg_dir.iterdir() if d.is_dir() and d.name.startswith("Expt")]
    if not expt_dirs:
        print(f"No experiment directories found in {lg_dir}")
        return
        
    for expt_dir in sorted(expt_dirs):
        summary_dir = expt_dir / "Summary Data" / "Performance Summary"
        if not summary_dir.exists():
            print(f"Summary directory not found in {expt_dir.name}")
            continue
            
        summary_files = list(summary_dir.glob("*Processed Data.csv"))
        for summary_file in sorted(summary_files):
            try:
                process_cell(expt_dir, summary_file)
            except Exception as e:
                print(f"Failed to process cell {summary_file.name}: {e}")
                
    print("\nLG M50T dataset preprocessing complete!")

if __name__ == "__main__":
    main()
