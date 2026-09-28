"""Checksum-bound Joule source intake for the separate SBI_0.1C experiment."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zlib

import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_inputs(data_root, audit_root, extracted_root, output_root):
    """Retain all source records and facts; do not infer phases, time or parameters."""
    data_root, audit_root = Path(data_root), Path(audit_root)
    extracted_root, output_root = Path(extracted_root), Path(output_root)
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
