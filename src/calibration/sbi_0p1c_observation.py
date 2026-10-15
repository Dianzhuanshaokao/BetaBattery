"""Joule Q/V source registration and approved observation encoding."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
import zlib

import numpy as np
import pandas as pd

# Keep the earlier import path while the implementation belongs to the prior workflow.
from calibration.sbi_0p1c_prior import decode_parameters, validate_prior


_DATE_PATH_COMPONENT = re.compile(r"20\d{2}(?:[-_]?\d{2}){2}")


def validate_output_root(path):
    """Refuse date-stamped run identifiers in output path components."""
    output = Path(path)
    if any(_DATE_PATH_COMPONENT.search(part) for part in output.parts):
        raise ValueError(f"date-like output path component is forbidden: {output}")
    return output


def load_config(path):
    config = json.loads(Path(path).read_text())
    if (config["experiment"] != "SBI_0.1C"
            or config["observation"]["shape"] != [100, 2]
            or config["observation"]["points"] != 100
            or config["observation"]["dtype"] != "float32"
            or config["observation"]["channels"] != ["Q_Ah/3.5", "(V_V-2.5)/1.7"]
            or config["observation"]["network_flattened_dimension"] != 200
            or any(config["observation"][key] is not False for key in
                   ("time_reconstructed", "experimental_noise_added", "clipping"))
            or config["protocol"]["mode"] != "CC-CV"):
        raise ValueError("unexpected independent SBI_0.1C contract")
    validate_prior(config)
    return config


def encode_qv(capacity_ah, voltage_v, config):
    """Interpolate the full source Q/V record; never invent time or rescale its capacity."""
    q = np.asarray(capacity_ah, dtype=float)
    v = np.asarray(voltage_v, dtype=float)
    if (q.ndim != 1 or v.shape != q.shape or len(q) < 2
            or not np.isfinite(q).all() or not np.isfinite(v).all()):
        raise ValueError("Q/V must be finite equally sized 1D arrays")
    if q[0] != 0 or np.any(np.diff(q) <= 0):
        raise ValueError("full Q/V requires zero capacity start and strictly increasing capacity")
    protocol = config["protocol"]
    q_grid = np.linspace(0, q[-1], config["observation"]["points"])
    v_grid = np.interp(q_grid, q, v)
    observation = np.column_stack((
        q_grid / protocol["nominal_capacity_ah"],
        (v_grid - protocol["lower_voltage_v"])
        / (protocol["upper_voltage_v"] - protocol["lower_voltage_v"]),
    ))
    return observation.astype(np.float32)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_inputs(data_root, audit_root, extracted_root, output_root):
    """Retain all source records and facts; do not infer phases, time or parameters."""
    data_root, audit_root = Path(data_root), Path(audit_root)
    extracted_root, output_root = Path(extracted_root), validate_output_root(output_root)
    target = output_root / "inputs"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    verification_path = data_root / "manifests/joule_discharge_verification.json"
    verification = json.loads(verification_path.read_text())
    if not verification["container"]["bytes_and_md5_match"]:
        raise ValueError("official source container was not verified")
    verified_volumes = []
    for volume in verification["volumes"]:
        filename = volume["filename"]
        if Path(filename).name != filename:
            raise ValueError("unsafe volume filename")
        path = data_root / "raw/discharge" / filename
        if (not volume["git_blob_sha1_match"] or path.stat().st_size != volume["bytes"]
                or sha256(path) != volume["sha256"]):
            raise ValueError(f"source volume changed: {path}")
        verified_volumes.append({"filename": filename, "bytes": volume["bytes"],
                                 "sha256": volume["sha256"]})
    inventory_path = audit_root / "file_inventory.csv"
    segments_path = audit_root / "capacity_segments.csv"
    members_path = audit_root / "archive_members.json"
    summary_path = audit_root / "audit.json"
    inventory = pd.read_csv(inventory_path)
    segments = pd.read_csv(segments_path)
    summary = json.loads(summary_path.read_text())
    members = {row["path"]: row for row in json.loads(members_path.read_text())}
    if (inventory.path.duplicated().any()
            or inventory.duplicated(["cell_id", "nominal_checkpoint_cycles"]).any()):
        raise ValueError("duplicate source or cell/RPT identity")
    if (set(inventory.path) != set(members) or len(inventory) != summary["archive_file_count"]
            or summary["crc_verified_files"] != len(inventory)
            or summary["fresh_F_directory_present"]):
        raise ValueError("Joule source audit coverage differs from the approved non-BOL archive")
    first_segments = segments[segments.segment_index.eq(0)].set_index("path")
    if not first_segments.index.is_unique:
        raise ValueError("duplicate first source segment")
    differences = {row["path"]: row["delta_ah"] for row in
                   verification["retention_crosscheck"]["unresolved_source_differences"]}
    records = []
    for row in inventory.itertuples(index=False):
        relative = PurePosixPath(row.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("unsafe source member path")
        path = extracted_root / str(relative)
        if not path.resolve().is_relative_to(extracted_root.resolve()):
            raise ValueError("source member escapes extracted root")
        raw = path.read_bytes()
        member = members[row.path]
        if (not row.crc_verified or len(raw) != row.bytes or len(raw) != member["bytes"]
                or zlib.crc32(raw) != member["crc32"] or row.crc32 != member["crc32"]
                or hashlib.sha256(raw).hexdigest() != row.sha256):
            raise ValueError(f"source member changed: {row.path}")
        first_q = float(first_segments.loc[row.path, "q_first_mah"])
        notes = []
        if row.capacity_reset_count:
            notes.append("capacity_reset")
        if first_q != 0:
            notes.append("nonzero_capacity_start")
        if row.path in differences:
            notes.append("retention_counter_mismatch")
        records.append({
            "source_member": row.path, "source_sha256": row.sha256,
            "source_bytes": row.bytes, "row_count": row.row_count,
            "cell_id": row.cell_id, "nominal_checkpoint_cycles": row.nominal_checkpoint_cycles,
            "capacity_reset_count": row.capacity_reset_count, "q_first_mah": first_q,
            "retention_delta_ah": differences.get(row.path),
            "quality_notes": json.dumps(notes), "time_axis_status": "absent_in_source",
            "phase_boundary_status": "not_observed", "bol_available": False,
        })
    frame = pd.DataFrame(records)
    manifest = {
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "parameter_dimension": 11, "parameter_semantics": "current_RPT_effective_parameters",
        "record_count": len(frame), "cell_count": int(frame.cell_id.nunique()),
        "records_with_quality_notes": int(frame.quality_notes.ne("[]").sum()),
        "bol_available": False, "observation_status": "not_encoded",
        "training_started": False, "simulation_started": False,
        "verified_volumes": verified_volumes,
        "source_audits": {str(path): sha256(path) for path in
                          (verification_path, inventory_path, segments_path, members_path, summary_path)},
        "source_values_modified": False,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".inputs_staging_", dir=output_root) as staging:
        stage = Path(staging)
        frame.to_csv(stage / "records.csv", index=False)
        manifest["records_sha256"] = sha256(stage / "records.csv")
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest


def prepare_observations(config_path, intake_root, extracted_root, output_root):
    config = load_config(config_path)
    intake_root, extracted_root = Path(intake_root), Path(extracted_root)
    output_root = validate_output_root(output_root)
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
