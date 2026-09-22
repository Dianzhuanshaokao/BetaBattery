import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.data_processing.audit_vito_mj1_layout import audit_vito_layout


CELL_IDS = [78, 79, 82, 83, 85, 86, 87, 88, 89, 91]
ARTIFACTS = [
    "summary.csv", "traces.csv", "measurements.csv", "metadata.json", "capacity_measurements.csv",
    "cccv_capacity_measurements.csv", "dcir_measurements.csv", "rpt_coverage.csv",
]


def _write_manifest(root: Path, include_all_cells: bool = True):
    source_manifest = json.loads(
        (Path("data/VITO_MJ1/manifests/vito_4tu_2021_source.json")).read_text()
    )
    selected = CELL_IDS if include_all_cells else CELL_IDS[:-1]
    payload = b"fixture"
    md5 = hashlib.md5(payload).hexdigest()
    for entry in source_manifest["files"]:
        if entry["cell_id"] in selected:
            entry["size_bytes"] = len(payload)
            entry["md5"] = md5
            path = root / "raw" / entry["name"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    source_manifest["files"] = [e for e in source_manifest["files"] if e["cell_id"] in selected]
    manifest_path = root / "manifests" / "vito_source.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(source_manifest))
    (manifest_path.parent / "schema.json").write_text(
        Path("data/VITO_MJ1/manifests/schema.json").read_text()
    )
    return manifest_path


def _write_cleaned(root: Path, cell_ids=CELL_IDS):
    for cell_id in cell_ids:
        cell_dir = root / "cleaned" / f"cell_{cell_id}"
        cell_dir.mkdir(parents=True, exist_ok=True)
        for name in ARTIFACTS:
            if name.endswith(".json"):
                (cell_dir / name).write_text("{}")
            elif name.endswith(".npy"):
                np.save(cell_dir / name, np.zeros((1, 100), dtype=np.float32))
            else:
                (cell_dir / name).write_text("fixture")


def test_audit_accepts_complete_fixture_without_touching_legacy_paths(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    _write_cleaned(tmp_path)
    legacy_raw = tmp_path / "raw"
    legacy_cleaned = tmp_path / "unrelated"
    legacy_raw.mkdir(parents=True, exist_ok=True)
    legacy_cleaned.mkdir(parents=True)

    report = audit_vito_layout(tmp_path, manifest_path=manifest_path)

    assert report["ok"] is True
    assert report["missing_source_files"] == []
    assert report["missing_cells"] == []
    assert legacy_raw.exists()
    assert legacy_cleaned.exists()


def test_audit_reports_missing_cell_and_source_without_mutation(tmp_path):
    manifest_path = _write_manifest(tmp_path, include_all_cells=True)
    _write_cleaned(tmp_path, cell_ids=CELL_IDS[:-1])
    manifest = json.loads(manifest_path.read_text())
    cell_91_name = next(entry["name"] for entry in manifest["files"] if entry["cell_id"] == 91)
    (tmp_path / "raw" / cell_91_name).unlink()

    report = audit_vito_layout(tmp_path, manifest_path=manifest_path)

    assert report["ok"] is False
    assert report["missing_cells"] == [91]
    assert len(report["missing_source_files"]) == 1


def test_audit_rejects_version_directories_and_redundant_cell_files(tmp_path):
    manifest = _write_manifest(tmp_path)
    _write_cleaned(tmp_path)
    (tmp_path/'cleaned'/'v1').mkdir()
    (tmp_path/'cleaned'/'cell_78'/'dva_input_curves.csv').write_text('duplicate')
    report = audit_vito_layout(tmp_path, manifest_path=manifest)
    assert not report['ok']
    assert report['unexpected_clean_entries'] == ['v1']
    assert report['unexpected_cell_files']['78'] == ['dva_input_curves.csv']
