import os
import subprocess
import urllib.request
import zipfile
import sys
import time
import shutil
from pathlib import Path

# Paths
workspace_dir = Path("/home/zxsun/BetaBattery")
data_dir = workspace_dir / "data"
output_dir = data_dir / "LG_M50T"

os.makedirs(data_dir, exist_ok=True)
os.makedirs(output_dir, exist_ok=True)

# List of files to download
files_to_download = [
    ("experiment_metadata.xlsx", "https://zenodo.org/api/records/10637534/files/experiment_metadata.xlsx/content"),
    ("Battery_Degradation_Data_example_notebook.ipynb", "https://zenodo.org/api/records/10637534/files/Battery_Degradation_Data_example_notebook.ipynb/content"),
    ("Expt 1 - Si-based Degradation.zip", "https://zenodo.org/api/records/10637534/files/Expt%201%20-%20Si-based%20Degradation.zip/content"),
    ("Expt 2,2 - C-based Degradation 2.zip", "https://zenodo.org/api/records/10637534/files/Expt%202,2%20-%20C-based%20Degradation%202.zip/content"),
    ("Expt 3 - Cathode Degradation and Li-Plating.zip", "https://zenodo.org/api/records/10637534/files/Expt%203%20-%20Cathode%20Degradation%20and%20Li-Plating.zip/content"),
    ("Expt 4 - Drive Cycle Aging (Control).zip", "https://zenodo.org/api/records/10637534/files/Expt%204%20-%20Drive%20Cycle%20Aging%20(Control).zip/content"),
    ("Expt 5 - Standard Cycle Aging (Control).zip", "https://zenodo.org/api/records/10637534/files/Expt%205%20-%20Standard%20Cycle%20Aging%20(Control).zip/content")
]

def download_file_aria2(url, dest_path):
    filename = dest_path.name
    print(f"\n[ARIA2] Downloading {filename} via aria2c...")
    cmd = [
        "aria2c",
        "-d", str(dest_path.parent),
        "-o", filename,
        "-x", "16",
        "-s", "16",
        "-j", "4",
        "--min-split-size=1M",
        "--allow-overwrite=true",
        "--summary-interval=10",
        url
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"aria2c failed with exit code {process.returncode}")

def download_file_curl(url, dest_path):
    filename = dest_path.name
    print(f"\n[CURL] Downloading {filename} via curl...")
    cmd = [
        "curl",
        "-L",
        "-o", str(dest_path),
        url
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in process.stdout:
        print(line, end="")
    process.wait()
    if process.returncode != 0:
        raise RuntimeError(f"curl failed with exit code {process.returncode}")

def unzip_file(zip_path, extract_to):
    print(f"\n[ZIP] Unzipping {zip_path.name} -> {extract_to}...")
    start_time = time.time()
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    duration = time.time() - start_time
    print(f"Completed unzipping {zip_path.name} in {duration:.1f}s.")

if __name__ == "__main__":
    has_aria2 = shutil.which("aria2c") is not None
    print(f"aria2c available: {has_aria2}")
    
    for filename, url in files_to_download:
        # Check if the extracted directory already exists to avoid re-downloading
        folder_renames = {
            "Expt 1 - Si-based Degradation.zip": "Expt1_Si",
            "Expt 2,2 - C-based Degradation 2.zip": "Expt2_C",
            "Expt 3 - Cathode Degradation and Li-Plating.zip": "Expt3_Cathode_Plating",
            "Expt 4 - Drive Cycle Aging (Control).zip": "Expt4_DriveCycle",
            "Expt 5 - Standard Cycle Aging (Control).zip": "Expt5_StandardCycle"
        }
        if filename in folder_renames:
            extracted_dir = output_dir / folder_renames[filename]
            if extracted_dir.exists():
                print(f"Extracted directory {extracted_dir.name} already exists. Skipping {filename}.")
                continue
                
        dest_file = output_dir / filename
        
        # Check if zip is corrupted
        is_corrupted = False

        if filename.endswith(".zip") and dest_file.exists():
            try:
                with zipfile.ZipFile(dest_file, 'r') as z:
                    # Test zip integrity
                    z.testzip()
            except Exception:
                print(f"Detected corrupted zip file: {filename}. Deleting and re-downloading...")
                os.remove(dest_file)
                is_corrupted = True
                
        # 1. Download
        if dest_file.exists() and not is_corrupted:
            print(f"\nFile {filename} already exists and is valid. Skipping download.")
        else:
            try:
                if filename.endswith(".zip"):
                    if has_aria2:
                        download_file_aria2(url, dest_file)
                    else:
                        download_file_curl(url, dest_file)
                else:
                    download_file_curl(url, dest_file)
            except Exception as e:
                print(f"Error downloading {filename}: {e}", file=sys.stderr)
                continue
        
        # 2. Unzip if it's a zip file
        if filename.endswith(".zip"):
            try:
                unzip_file(dest_file, output_dir)
                
                # Automatically rename extracted folders to clean names
                folder_renames = {
                    "Expt 1 - Si-based Degradation": "Expt1_Si",
                    "Expt 2,2 - C-based Degradation 2": "Expt2_C",
                    "Expt 3 - Cathode Degradation and Li-Plating": "Expt3_Cathode_Plating",
                    "Expt 4 - Drive Cycle Aging (Control)": "Expt4_DriveCycle",
                    "Expt 5 - Standard Cycle Aging (Control)": "Expt5_StandardCycle"
                }
                for raw_name, clean_name in folder_renames.items():
                    raw_path = output_dir / raw_name
                    clean_path = output_dir / clean_name
                    if raw_path.exists():
                        if clean_path.exists():
                            shutil.rmtree(clean_path)
                        os.rename(raw_path, clean_path)
                        print(f"Renamed folder: {raw_name} -> {clean_name}")
                        
                print(f"Successfully processed {filename}.")
                # Delete zip file to save disk space
                if dest_file.exists():
                    os.remove(dest_file)
                    print(f"Removed zip file: {dest_file.name} to save space.")
            except Exception as e:
                print(f"Error unzipping {filename}: {e}", file=sys.stderr)
                # If unzipping failed, delete the zip file so next run can re-download
                if dest_file.exists():
                    os.remove(dest_file)
                continue
        else:
            print(f"Successfully downloaded: {filename}")

    print("\nAll files downloaded and processed successfully!")

