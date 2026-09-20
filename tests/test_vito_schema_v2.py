import json
from pathlib import Path

import pytest


MANIFEST_DIR = Path("data/VITO_MJ1/manifests")


def test_vito_schema_declares_required_artifacts_and_columns():
    schema = json.loads((MANIFEST_DIR / "schema_v2.json").read_text())
    required_artifacts = {
        "summary.csv", "cycle_summary.csv", "traces.csv", "protocol.json",
        "dva_input_curves.csv",
        "inference_curve.csv", "blind_check_curve.csv", "observation_100",
        "preprocessing_manifest.json",
    }
    assert required_artifacts <= schema["artifacts"].keys()
    assert all({"format", "path"} <= declaration.keys() for declaration in schema["artifacts"].values())
    assert {"required_keys"} <= schema["artifacts"]["protocol.json"].keys()
    assert {"required_keys"} <= schema["artifacts"]["preprocessing_manifest.json"].keys()
    assert schema["schema_version"] == "2"
    assert schema["artifacts"]["observation_100"]["shape"] == [1, 100]
    assert "current_a" in schema["columns"]["traces.csv"]
    assert "temperature_k" in schema["columns"]["summary.csv"]
    assert "event_id" in schema["columns"]["cycle_summary.csv"]
    assert "cycle" not in schema["columns"]["cycle_summary.csv"]
    assert "rpt_id" in schema["columns"]["summary.csv"]
    assert "dtype" in schema["columns"]["traces.csv"]["current_a"]
    assert "unit" in schema["columns"]["traces.csv"]["current_a"]


def test_vito_source_manifest_is_restricted_to_approved_25c_cells():
    manifest = json.loads((MANIFEST_DIR / "vito_4tu_2021_source.json").read_text())
    assert manifest["record_doi"] == "10.4121/13739296.v1"
    assert manifest["record_id"] == "13739296"
    assert manifest["license"] == "CC BY-NC 4.0"
    files = manifest["files"]
    assert {entry["cell_id"] for entry in files} == {78, 79, 82, 83, 85, 86, 87, 88, 89, 91}
    assert {entry["temperature_k"] for entry in files} == {298.15}
    required = {"cell_id", "temperature_k", "protocol_family", "name", "url", "size_bytes", "md5"}
    assert all(required <= entry.keys() for entry in files)
    assert all(len(entry["md5"]) == 32 for entry in files)
    assert not any("T45" in entry["name"] or "Joule" in entry["name"] for entry in files)


def test_vito_sha256_audit_index_covers_all_source_files():
    manifest = json.loads((MANIFEST_DIR / "vito_4tu_2021_source.json").read_text())
    checksum_lines = (MANIFEST_DIR / "checksums.sha256").read_text().splitlines()
    indexed_names = {line.split(maxsplit=1)[1] for line in checksum_lines}

    assert len(checksum_lines) == 10
    assert indexed_names == {entry["name"] for entry in manifest["files"]}
    assert all(len(line.split(maxsplit=1)[0]) == 64 for line in checksum_lines)


def test_sbi_model_provenance_records_identity_limit_and_exact_preprocessing():
    provenance = json.loads((MANIFEST_DIR / "sbi_mj1_model_provenance.json").read_text())

    assert provenance["local_model_sha256"] == "ded99f1454d14cca03414cf840b4e198915d74aa7d490a6b3b9dfa1522b68c54"
    assert provenance["identity_status"] == "content_signature_matches_publication_official_artifact_hash_unavailable"
    assert provenance["pickle_content_signature"]["training_observation_shape"] == [50000, 100]
    assert provenance["preprocessing_contract"]["typical_time_s"] == "3600*rated_capacity_ah*dod/abs(constant_current_a)"
    assert provenance["rate_contract"]["validated_c_rates"] == [0.05, 1.0 / 3.0, 0.5, 1.0]
    assert provenance["rate_contract"]["dynamic_driving_profiles"] == "prohibited"


def test_gitignore_preserves_manifests_but_ignores_downloaded_data():
    gitignore = Path(".gitignore").read_text()
    assert "data/**" in gitignore
    assert "!data/VITO_MJ1/manifests/*.json" in gitignore
    assert "!data/VITO_MJ1/manifests/*.sha256" in gitignore
    assert "!data/LG_MJ1/manifests/*.json" not in gitignore


def test_vito_directory_skeleton_has_clean_raw_ignore_and_placeholders():
    data_root = Path("data/VITO_MJ1")
    raw_gitignore = data_root / "sources" / "vito_4tu_2021" / "raw" / ".gitignore"

    assert raw_gitignore.read_text().splitlines() == [
        "# Raw VITO files are large licensed inputs and must never be committed.",
        "*",
        "!.gitignore",
    ]
    assert (data_root / "sources" / "vito_4tu_2021" / "metadata" / ".gitkeep").is_file()
    assert (
        data_root / "cleaned" / "schema_v2" / "vito_4tu_2021" / "cells" / ".gitkeep"
    ).is_file()


def test_manifest_loader_resolves_schema_next_to_source_manifest(tmp_path):
    from data_ingestion.vito_manifest import load_source_manifest

    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    source_path = manifest_dir / "vito_4tu_2021_source.json"
    schema_path = manifest_dir / "schema_v2.json"
    source_path.write_text((MANIFEST_DIR / source_path.name).read_text())
    schema_path.write_text((MANIFEST_DIR / schema_path.name).read_text())

    manifest = load_source_manifest(source_path, selected_cell_ids={78})

    assert [entry["cell_id"] for entry in manifest["files"]] == [78]


def test_manifest_loader_validates_schema_and_selected_cells():
    from data_ingestion.vito_manifest import load_source_manifest

    manifest = load_source_manifest(MANIFEST_DIR / "vito_4tu_2021_source.json", selected_cell_ids={78, 91})
    assert {entry["cell_id"] for entry in manifest["files"]} == {78, 91}


def test_manifest_loader_rejects_extra_or_duplicate_cells(tmp_path):
    from data_ingestion.vito_manifest import load_source_manifest

    (tmp_path / "schema_v2.json").write_text((MANIFEST_DIR / "schema_v2.json").read_text())
    source = json.loads((MANIFEST_DIR / "vito_4tu_2021_source.json").read_text())
    source["files"].append(dict(source["files"][0], cell_id=999))
    extra = tmp_path / "extra.json"
    extra.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="active cell set"):
        load_source_manifest(extra)

    source["files"] = source["files"][:-1]
    source["files"].append(dict(source["files"][0]))
    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="duplicate"):
        load_source_manifest(duplicate)


def test_manifest_loader_rejects_wrong_schema_or_processing_version(tmp_path):
    from data_ingestion.vito_manifest import load_source_manifest

    (tmp_path / "schema_v2.json").write_text((MANIFEST_DIR / "schema_v2.json").read_text())
    source = json.loads((MANIFEST_DIR / "vito_4tu_2021_source.json").read_text())
    source["schema_version"] = "1"
    wrong_schema = tmp_path / "wrong-schema.json"
    wrong_schema.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="schema version"):
        load_source_manifest(wrong_schema)

    source["schema_version"] = "2"
    source["processing_version"] = "schema-v1"
    wrong_processing = tmp_path / "wrong-processing.json"
    wrong_processing.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="processing version"):
        load_source_manifest(wrong_processing)
