import json
from pathlib import Path


MANIFEST_DIR = Path("data/LG_MJ1/manifests")


def test_vito_schema_declares_required_artifacts_and_columns():
    schema = json.loads((MANIFEST_DIR / "schema_v2.json").read_text())
    assert schema["schema_version"] == "2"
    assert schema["artifacts"]["observation_100"]["shape"] == [1, 100]
    assert "current_a" in schema["columns"]["traces.csv"]
    assert "temperature_k" in schema["columns"]["summary.csv"]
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


def test_gitignore_preserves_manifests_but_ignores_downloaded_data():
    gitignore = Path(".gitignore").read_text()
    assert "data/**" in gitignore
    assert "!data/LG_MJ1/manifests/*.json" in gitignore
    assert "!data/LG_MJ1/manifests/*.sha256" in gitignore


def test_manifest_loader_validates_schema_and_selected_cells():
    from data_ingestion.vito_manifest import load_source_manifest

    manifest = load_source_manifest(MANIFEST_DIR / "vito_4tu_2021_source.json", selected_cell_ids={78, 91})
    assert {entry["cell_id"] for entry in manifest["files"]} == {78, 91}
