#!/usr/bin/env python
"""Run only the explicitly approved SBI_0.1C forward budget on its requested Slurm node."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile

import numpy as np

from calibration.sbi_0p1c_dfn_pilot import draw_candidates, run_pilot
from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_observation import load_config


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "configs/sbi_0p1c_physical_prior.json")
    parser.add_argument("--pilot-config", type=Path, default=root / "configs/sbi_0p1c_pilot.json")
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.getenv("BETABATTERY_DATA_DIR", root / "data")))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    pilot = json.loads(args.pilot_config.read_text())
    if sha256(args.config) != pilot["base_config_sha256"]:
        raise ValueError("base observation/prior contract changed since pilot approval")
    if not pilot["approved"] or pilot["training_allowed"] or pilot["replace_failed_candidates"]:
        raise ValueError("expected an approved diagnostic-only, no-refill pilot budget")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("DFN trials must run through Slurm, not on the login node")
    node = os.environ.get("SLURMD_NODENAME", socket.gethostname()).split(".")[0]
    if node != pilot["node"]:
        raise RuntimeError(f'pilot approved for {pilot["node"]}, not {node}')
    candidates = draw_candidates(config, pilot)
    candidate_hash = hashlib.sha256(np.asarray(candidates, dtype="<f8").tobytes()).hexdigest()
    if ("candidate_coordinates_sha256" in pilot
            and pilot["candidate_coordinates_sha256"] != candidate_hash):
        raise ValueError("forward candidates changed since pilot approval")
    old_model = args.data_root / "VITO_MJ1/inference_MJ1_new_200.pkl"
    old_model_hash = sha256(old_model) if old_model.exists() else None
    if old_model_hash is not None and old_model_hash != config["protected_pretrained_model_sha256"]:
        raise ValueError("protected 1C model hash changed")
    degradation_prior = root / "configs/mj1_li2025_7d_informative_prior.json"
    degradation_hash = sha256(degradation_prior)
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output_dir.parent).free < 5 * 1024**3:
        raise OSError("pilot results filesystem has less than 5 GiB free")
    with tempfile.TemporaryFile(dir=args.output_dir.parent) as probe:
        probe.write(b"SBI_0.1C write probe")
        probe.flush()
    metadata = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "node": node,
        "base_config_sha256": sha256(args.config), "pilot_config_sha256": sha256(args.pilot_config),
        "protected_1c_model_sha256": old_model_hash, "7d_prior_sha256": degradation_hash,
        "protected_1c_model_status": "hash_verified" if old_model_hash else "absent_not_required",
        "author_source_sha256": config["prior"]["source_sha256"],
        "author_source_status": "registered_provenance_not_read_at_runtime",
        "candidate_coordinates_sha256": candidate_hash,
        "package_versions": {name: importlib.metadata.version(name) for name in ("pybamm", "casadi", "numpy", "pandas")},
        "source_sha256": {str(path.relative_to(root)): sha256(path) for path in (
            Path(__file__), root / "src/calibration/sbi_0p1c_dfn_pilot.py",
            root / "src/calibration/sbi_0p1c_observation.py",
            root / "src/calibration/sbi_0p1c_prior.py", root / "src/calibration/sbi_0p1c_initial_state.py",
            root / "src/degradation/initialization.py", root / "configs/cell_specs/lg_mj1_spec.py")},
    }
    if "source_sha256" in pilot and pilot["source_sha256"] != metadata["source_sha256"]:
        raise ValueError("forward code changed since pilot approval")
    print(json.dumps(metadata, indent=2), flush=True)
    report = run_pilot(config, pilot, args.output_dir, metadata=metadata)
    if ((old_model_hash is not None and sha256(old_model) != old_model_hash)
            or sha256(degradation_prior) != degradation_hash):
        raise RuntimeError("protected model or degradation prior changed during pilot")
    print(json.dumps(report, indent=2), flush=True)
    if report["status"] == "aborted_configuration_error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
