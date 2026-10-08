"""Encode audited experimental Q/V; preserve every source record and rejection reason."""

import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pybamm

from calibration.sbi_0p1c_intake import sha256
from calibration.sbi_0p1c_observation import encode_qv, load_config
from calibration.sbi_0p1c_prior import domain_diagnostics, sample_prior
from calibration.sbi_0p1c_initial_state import snapshot_parameters


def prepare_observations(config_path, intake_root, extracted_root, output_root):
    config = load_config(config_path)
    intake_root, extracted_root = Path(intake_root), Path(extracted_root)
    output_root = Path(output_root)
    target = output_root / "observations"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    intake_manifest = json.loads((intake_root / "manifest.json").read_text())
    records_path = intake_root / "records.csv"
    if sha256(records_path) != intake_manifest["records_sha256"]:
        raise ValueError("registered source records changed")
    records = pd.read_csv(records_path)
    if len(records) != intake_manifest["record_count"]:
        raise ValueError("source record count changed")
    output_root.mkdir(parents=True, exist_ok=True)
    encoded = 0
    summaries = []
    with tempfile.TemporaryDirectory(prefix=".observations_staging_", dir=output_root) as staging:
        stage = Path(staging)
        for row in records.itertuples(index=False):
            source = extracted_root / row.source_member
            if (not source.resolve().is_relative_to(extracted_root.resolve())
                    or sha256(source) != row.source_sha256):
                raise ValueError(f"registered source member changed: {row.source_member}")
            curve = pd.read_csv(source, index_col=0)
            if curve.columns.tolist() != ["0", "1"]:
                raise ValueError("unexpected Q/V source columns")
            relative = Path(f"cell_{row.cell_id}") / f"rpt_{row.nominal_checkpoint_cycles}"
            directory = stage / relative
            directory.mkdir(parents=True)
            report = {
                "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
                "cell_id": row.cell_id, "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
                "source_member": row.source_member, "source_sha256": row.source_sha256,
                "quality_notes": json.loads(row.quality_notes), "bol_available": False,
                "protocol_provenance": "paper nominal CC-CV, not measured I/Step",
                "time_reconstructed": False, "experimental_noise_added": False,
            }
            try:
                observation = encode_qv(curve["0"].to_numpy() / 1000, curve["1"].to_numpy(), config)
            except ValueError as error:
                report.update(status="source_curve_not_encodable", error=str(error))
            else:
                path = directory / "observation_qv.npy"
                np.save(path, observation)
                encoded += 1
                report.update(status="encoded_not_inferred", observation_shape=[100, 2],
                              observation_dtype="float32", observation_sha256=sha256(path),
                              endpoint_capacity_ah=float(curve["0"].iloc[-1] / 1000),
                              endpoint_voltage_v=float(curve["1"].iloc[-1]))
            (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            summaries.append({"cell_id": row.cell_id,
                              "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
                              "source_member": row.source_member, "status": report["status"],
                              "quality_notes": row.quality_notes, "report": str(relative / "report.json")})
        pd.DataFrame(summaries).to_csv(stage / "records.csv", index=False)
        manifest = {
            "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
            "record_count": len(records), "encoded_count": encoded,
            "not_encoded_count": len(records) - encoded,
            "observation_shape": [100, 2], "network_dimension": 200,
            "config_sha256": sha256(config_path),
            "intake_manifest_sha256": sha256(intake_root / "manifest.json"),
            "bol_available": False, "training_started": False, "simulation_started": False,
            "posterior_generated": False,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest


def prepare_prior(config_path, count, seed, output_root, max_proposals=None):
    """Publish mathematical draws and static checks; no forward or posterior."""
    config = load_config(config_path)
    output_root = Path(output_root)
    target = output_root / "prior"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    coordinates, sampling = sample_prior(config, count, seed=seed, max_proposals=max_proposals)
    domain = domain_diagnostics(coordinates, config)
    for sample in coordinates:
        snapshot_parameters(sample, config)
    report = {
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "status": "mathematical_prior_and_static_mapping_validated_not_solved",
        "prior_kind": config["prior"]["kind"], "prior_version": config["prior"]["version"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_versions": {"numpy": np.__version__, "pybamm": pybamm.__version__},
        "code_sha256": {name: sha256(Path(__file__).with_name(name)) for name in
                        ("sbi_0p1c_prior.py", "sbi_0p1c_initial_state.py",
                         "sbi_0p1c_observation.py", "sbi_0p1c_preparation.py")},
        "prior": config["prior"], "config_sha256": sha256(config_path),
        "author_source_status": "registered_provenance_not_read_at_runtime",
        "sampling": sampling, "candidate_count": len(coordinates),
        "static_mapping_checked_count": len(coordinates),
        "ocv_range_v": [float(domain["ocv_v"].min()), float(domain["ocv_v"].max())],
        "algebraic_initialization_solved": False, "simulation_started": False,
        "training_started": False, "posterior_generated": False,
        "compute_budget": config["compute_budget"],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prior_staging_", dir=output_root) as staging:
        stage = Path(staging)
        np.save(stage / "candidates_11.npy", coordinates)
        report["candidates_sha256"] = sha256(stage / "candidates_11.npy")
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return report
