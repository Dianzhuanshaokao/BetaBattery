import os
import zipfile
import pandas as pd
import numpy as np
from pathlib import Path

# Paths
workspace_dir = Path("/home/zxsun/BetaBattery")
data_dir = workspace_dir / "data"
output_dir = data_dir / "CALCE"
os.makedirs(output_dir, exist_ok=True)

# List of ZIP files and their corresponding output names/rules
# Format: (zip_filename, output_name_prefix, target_step_type)
# target_step_type: 'ocv', 'initial_capacity', 'dynamic'
rules = [
    ("SP1_25C_LC_OCV_11_5_2015.zip", "SP1_25C_LC_OCV_11_5_2015", "ocv"),
    ("SP1_Initial%20capacity_10_16_2015.zip", "SP1_Initial_capacity_10_16_2015", "initial_capacity"),
    ("SP2_25C_DST.zip", "SP2_25C_DST", "dynamic"),
    ("SP2_25C_FUDS.zip", "SP2_25C_FUDS", "dynamic"),
    ("SP2_25C_US06.zip", "SP2_25C_US06", "dynamic"),
    ("SP2_Initial_capacity_10_16_2015.zip", "SP2_Initial_capacity_10_16_2015", "initial_capacity")
]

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

for zip_name, out_prefix, step_type in rules:
    zf_path = data_dir / zip_name
    if not zf_path.exists():
        # Try unescaping percent encoding
        from urllib.parse import unquote
        zf_path = data_dir / unquote(zip_name)
        if not zf_path.exists():
            print(f"Skipping {zip_name} (file not found).")
            continue
            
    print(f"\nProcessing {zf_path.name}...")
    with zipfile.ZipFile(zf_path) as z:
        for fname in sorted(z.namelist()):
            print(f"  File inside ZIP: {fname}")
            with z.open(fname) as f:
                xl = pd.ExcelFile(f)
                
                # Sheet selection
                sname = None
                for sheet in ['Channel_1-008', 'Channel_1-015', 'SP20-OCVSOC-0.05C', 'Sheet1']:
                    if sheet in xl.sheet_names:
                        sname = sheet
                        break
                if not sname:
                    sname = [s for s in xl.sheet_names if s != 'Info'][0]
                print(f"    Selected sheet: {sname}")
                
                df = xl.parse(sname)
                df.columns = [col.strip() for col in df.columns]
                
                # Determine step column and index
                step_col = None
                for col in ['Step_Index', 'Pgm step', 'Step', 'Step ID']:
                    if col in df.columns:
                        step_col = col
                        break
                if not step_col:
                    print("    [ERROR] No step column found!")
                    continue
                
                # Target step selection based on type
                if step_type == 'ocv':
                    target_step = 3
                elif step_type == 'initial_capacity':
                    target_step = 6
                elif step_type == 'dynamic':
                    target_step = 7
                else:
                    raise ValueError(f"Unknown step type: {step_type}")
                
                print(f"    Target Step Index: {target_step} (column: {step_col})")
                df_step = df[df[step_col] == target_step].copy()
                if df_step.empty:
                    print(f"    [ERROR] Step {target_step} is empty in this file!")
                    continue
                
                # Identify time, current, voltage
                time_col = 'Test_Time(s)' if 'Test_Time(s)' in df_step.columns else ('Duration (sec)' if 'Duration (sec)' in df_step.columns else None)
                curr_col = 'Current(A)' if 'Current(A)' in df_step.columns else ('mA' if 'mA' in df_step.columns else None)
                volt_col = 'Voltage(V)' if 'Voltage(V)' in df_step.columns else ('mV' if 'mV' in df_step.columns else None)
                
                if not all([time_col, curr_col, volt_col]):
                    print(f"    [ERROR] Missing required columns. Found time: {time_col}, current: {curr_col}, voltage: {volt_col}")
                    continue
                
                # Convert Current to Amperes and Voltage to Volts
                df_step['current_a'] = df_step[curr_col].astype(float)
                if curr_col == 'mA':
                    df_step['current_a'] /= 1000.0
                    
                df_step['voltage_v'] = df_step[volt_col].astype(float)
                if volt_col == 'mV':
                    df_step['voltage_v'] /= 1000.0
                
                # Clean up elapsed time
                df_step['elapsed_time'] = df_step[time_col] - df_step[time_col].iloc[0]
                
                # Compute cumulative capacity in Ah by integrating current
                dt = df_step['elapsed_time'].diff().fillna(0.0)
                # Discharge capacity is positive and cumulative
                df_step['capacity_ah'] = (-(df_step['current_a']) * dt).cumsum() / 3600.0
                
                # Downsample to 30s
                df_resampled = downsample_to_30s(df_step, 'elapsed_time')
                
                # Align columns
                df_out = pd.DataFrame({
                    "checkpoint": 1,
                    "trace_role": "low_rate_discharge",
                    "time_s": df_resampled['time_s'],
                    "current_a": df_resampled['current_a'],
                    "voltage_v": df_resampled['voltage_v'],
                    "capacity_ah": df_resampled['capacity_ah']
                })
                
                # Formulate output filename
                # If there are multiple files inside the zip, append suffix (like _50SOC or _80SOC)
                base_fname = Path(fname).stem
                if '50SOC' in base_fname or '50%SOC' in base_fname:
                    suffix = "_50SOC"
                elif '80SOC' in base_fname or '80%SOC' in base_fname:
                    suffix = "_80SOC"
                else:
                    suffix = ""
                    
                out_name = f"{out_prefix}{suffix}.csv"
                out_path = output_dir / out_name
                df_out.to_csv(out_path, index=False)
                print(f"    Saved cleaned trace to: {out_path.relative_to(workspace_dir)} ({len(df_out)} rows)")

print("\nDone processing all CALCE datasets.")
