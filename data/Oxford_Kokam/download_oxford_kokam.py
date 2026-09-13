import argparse
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


WORKSPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE_DIR / "data" / "Oxford_Kokam"

FILES_TO_DOWNLOAD = [
    (
        "Readme.txt",
        "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac/files/m43cc05e7c5f1245f4895d9dbd495e52f",
    ),
    (
        "Oxford_Battery_Degradation_Dataset_1.mat",
        "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac/files/m5ac36a1e2073852e4f1f7dee647909a7",
    ),
]

EXAMPLE_FILE = (
    "ExampleDC_C1.mat",
    "https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac/files/me9fc40a60ac98708f1b73f3a836548e9",
)


def download_with_curl(url: str, dest_path: Path) -> None:
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    cmd = ["curl", "-L", "--fail", "--continue-at", "-", "-o", str(tmp_path), url]
    subprocess.run(cmd, check=True)
    tmp_path.replace(dest_path)


def download_with_urllib(url: str, dest_path: Path) -> None:
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    with urllib.request.urlopen(url) as response, tmp_path.open("ab") as output:
        shutil.copyfileobj(response, output)
    tmp_path.replace(dest_path)


def download_file(url: str, dest_path: Path, overwrite: bool = False) -> None:
    if dest_path.exists() and dest_path.stat().st_size > 0 and not overwrite:
        print(f"File exists, skipping: {dest_path}")
        return

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl"):
        download_with_curl(url, dest_path)
    else:
        download_with_urllib(url, dest_path)
    print(f"Downloaded: {dest_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Oxford Kokam battery degradation data from ORA.")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--include-example", action="store_true", help="Also download the small first-cycle example file.")
    parser.add_argument("--overwrite", action="store_true", help="Re-download files even if they already exist.")
    args = parser.parse_args()

    files = list(FILES_TO_DOWNLOAD)
    if args.include_example:
        files.append(EXAMPLE_FILE)

    for filename, url in files:
        download_file(url, args.output_dir / filename, overwrite=args.overwrite)

    return 0


if __name__ == "__main__":
    sys.exit(main())
