import json
import hashlib
from pathlib import Path
import zlib

import pandas as pd
import pytest

from data_processing.mj1_raw_qv import register_inputs


@pytest.fixture
def sources(tmp_path):
    data = tmp_path / "data"
    audit = tmp_path / "audit"
    extracted = tmp_path / "extracted"
    (data / "raw/discharge").mkdir(parents=True)
    audit.mkdir()
    extracted.mkdir()
    raw_archive = data / "raw/discharge/discharge.vol1.egg"
    raw_archive.write_bytes(b"verified test volume")
    verification = {
        "container": {"bytes_and_md5_match": True},
        "volumes": [{"filename": raw_archive.name, "bytes": raw_archive.stat().st_size,
                     "sha256": hashlib.sha256(raw_archive.read_bytes()).hexdigest(),
                     "git_blob_sha1_match": True}],
        "retention_crosscheck": {"unresolved_source_differences": [
            {"path": "D/D_1.csv", "delta_ah": 0.00797}]},
    }
    (data / "manifests").mkdir()
    (data / "manifests/joule_discharge_verification.json").write_text(json.dumps(verification))
    inventory, members, segments = [], [], []
    for cell_id in (1, 67):
        member = f"D/D_{cell_id}.csv"
        path = extracted / member
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b",0,1\n0,0,4.2\n1,3190,2.5\n")
        raw = path.read_bytes()
        inventory.append({"path": member, "cell_id": cell_id, "nominal_checkpoint_cycles": 100,
                          "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                          "crc32": zlib.crc32(raw), "crc_verified": True,
                          "row_count": 2, "capacity_reset_count": int(cell_id == 67)})
        members.append({"path": member, "bytes": len(raw), "crc32": zlib.crc32(raw)})
        segments.append({"path": member, "segment_index": 0,
                         "q_first_mah": 148.354 if cell_id == 67 else 0.0})
    pd.DataFrame(inventory).to_csv(audit / "file_inventory.csv", index=False)
    pd.DataFrame(segments).to_csv(audit / "capacity_segments.csv", index=False)
    (audit / "archive_members.json").write_text(json.dumps(members))
    (audit / "audit.json").write_text(json.dumps({"archive_file_count": 2, "crc_verified_files": 2,
                                               "fresh_F_directory_present": False}))
    return data, audit, extracted, tmp_path / "SBI_0.1C"


def test_intake_preserves_every_source_and_quality_fact_without_making_observations(sources):
    data, audit, extracted, output = sources
    manifest = register_inputs(data, audit, extracted, output)
    rows = pd.read_csv(output / "11d-inputs/records.csv")
    assert len(rows) == 2
    assert set(rows.cell_id) == {1, 67}
    assert manifest["dataset_role"] == "Joule-adapted"
    assert manifest["parameter_dimension"] == 11
    assert manifest["observation_status"] == "not_encoded"
    assert manifest["training_started"] is False
    assert manifest["simulation_started"] is False
    assert manifest["bol_available"] is False
    assert all(rows.time_axis_status == "absent_in_source")
    flagged = rows.set_index("cell_id")
    assert "retention_counter_mismatch" in json.loads(flagged.loc[1, "quality_notes"])
    assert "capacity_reset" in json.loads(flagged.loc[67, "quality_notes"])
    assert "nonzero_capacity_start" in json.loads(flagged.loc[67, "quality_notes"])
    assert not list(output.rglob("*.npy"))


def test_intake_rejects_source_hash_change(sources):
    data, audit, extracted, output = sources
    (extracted / "D/D_1.csv").write_bytes(b"changed source")
    with pytest.raises(ValueError, match="source member"):
        register_inputs(data, audit, extracted, output)
    assert not (output / "11d-inputs").exists()


def test_intake_refuses_to_overwrite_existing_results(sources):
    data, audit, extracted, output = sources
    register_inputs(data, audit, extracted, output)
    before = (output / "11d-inputs/manifest.json").read_bytes()
    with pytest.raises(FileExistsError):
        register_inputs(data, audit, extracted, output)
    assert (output / "11d-inputs/manifest.json").read_bytes() == before


def test_intake_rejects_duplicate_cell_rpt_identity(sources):
    data, audit, extracted, output = sources
    inventory = pd.read_csv(audit / "file_inventory.csv")
    inventory.loc[1, "cell_id"] = 1
    inventory.to_csv(audit / "file_inventory.csv", index=False)
    with pytest.raises(ValueError, match="cell/RPT"):
        register_inputs(data, audit, extracted, output)
