import csv
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pytest

from calibration.sbi_0p1c_split import prepare_real_split


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/internal/sbi_0p1c_real_split.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def real_observations(tmp_path):
    root = tmp_path / "observations"
    root.mkdir()
    rows = []
    for cid, sequence in enumerate(product("MDH", repeat=4), 1):
        history = "D" + "".join(sequence)
        for cycle in (100, 200, 300, 400, 500):
            relative = Path(f"cell_{cid}/rpt_{cycle}")
            directory = root / relative
            directory.mkdir(parents=True)
            member = f"{history[:cycle // 100]}/{history[:cycle // 100]}_{cid}.csv"
            rejected = cid in {67, 74, 75, 78} and cycle == 100
            notes = ["capacity_reset"] if rejected else ["retention_counter_mismatch"] if cid == 1 else []
            report = {
                "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
                "cell_id": cid, "nominal_checkpoint_cycles": cycle,
                "source_member": member, "source_sha256": hashlib.sha256(member.encode()).hexdigest(),
                "quality_notes": notes,
                "status": "source_curve_not_encodable" if rejected else "encoded_not_inferred",
            }
            if rejected:
                report["error"] = "source capacity reset; do not repair"
            else:
                path = directory / "observation_qv.npy"
                np.save(path, np.zeros((100, 2), dtype=np.float32))
                report["observation_sha256"] = digest(path)
            (directory / "report.json").write_text(json.dumps(report))
            rows.append({"cell_id": cid, "nominal_checkpoint_cycles": cycle,
                         "source_member": member, "status": report["status"],
                         "quality_notes": json.dumps(notes), "report": str(relative / "report.json")})
    with (root / "records.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / "manifest.json").write_text(json.dumps({
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "record_count": 405, "encoded_count": 401, "not_encoded_count": 4,
    }))
    return root


def test_split_preserves_whole_cells_all_records_and_rejection_reasons(real_observations, tmp_path):
    before = {str(p.relative_to(real_observations)): digest(p)
              for p in real_observations.rglob("*") if p.is_file()}
    report = prepare_real_split(CONFIG, real_observations, tmp_path / "output")
    assert report["status"] == "real_cell_split_frozen_not_inferred"
    assert report["cell_counts"] == {"development": 57, "validation": 12, "test": 12}
    assert report["record_counts"] == {"development": 285, "validation": 60, "test": 60}
    assert report["encoded_counts"] == {"development": 284, "validation": 58, "test": 59}
    assert report["rejected_counts"] == {"development": 1, "validation": 2, "test": 1}
    output = tmp_path / "output/real_split"
    with (output / "records.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 405
    for cid in range(1, 82):
        assert len({r["split"] for r in rows if int(r["cell_id"]) == cid}) == 1
    rejected = [r for r in rows if r["status"] == "source_curve_not_encodable"]
    assert {int(r["cell_id"]) for r in rejected} == {67, 74, 75, 78}
    assert all(r["rejection_reason"] == "source capacity reset; do not repair" for r in rejected)
    assert all(not r["observation"] and not r["observation_sha256"] for r in rejected)
    assert json.loads(next(r for r in rows if r["cell_id"] == "1")["quality_notes"]) == ["retention_counter_mismatch"]
    assert not list(output.rglob("*.npy"))
    for relative, expected in before.items():
        assert digest(real_observations / relative) == expected
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["files_sha256"]["records.csv"] == digest(output / "records.csv")
    assert manifest["split_config_sha256"] == digest(CONFIG)
    assert manifest["dataset_role"] == "Joule-adapted"
    assert manifest["simulation_started"] is False and manifest["training_started"] is False


def test_frozen_ids_balance_all_stages_and_cover_all_nine_pairs():
    config = json.loads(CONFIG.read_text())
    histories = dict(enumerate(product("MDH", repeat=4), 1))
    for name, ids in config["cell_ids"].items():
        per_protocol = 19 if name == "development" else 4
        for stage in range(4):
            assert Counter(histories[c][stage] for c in ids) == {p: per_protocol for p in "MDH"}
        for a, b in combinations(range(4), 2):
            counts = Counter((histories[c][a], histories[c][b]) for c in ids)
            assert set(counts) == set(product("MDH", repeat=2))
            if name != "development":
                assert set(counts.values()) == {1, 2}


def test_old_stage_balanced_draft_is_rejected_for_incomplete_pair_coverage(real_observations, tmp_path):
    config = json.loads(CONFIG.read_text())
    validation = [8, 13, 19, 23, 32, 36, 39, 53, 57, 64, 72, 76]
    test = [2, 7, 11, 24, 34, 38, 42, 51, 61, 65, 78, 79]
    config["cell_ids"] = {
        "development": sorted(set(range(1, 82)) - set(validation) - set(test)),
        "validation": validation, "test": test,
    }
    path = tmp_path / "old_draft.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="all nine pairs"):
        prepare_real_split(path, real_observations, tmp_path / "output")
    assert not (tmp_path / "output/real_split").exists()


@pytest.mark.parametrize("problem,match", [
    ("overlap", "cell allocation"),
    ("duplicate", "cell allocation"),
    ("wrong_count", "cell allocation"),
    ("wrong_dataset", "Joule-adapted"),
])
def test_invalid_config_is_rejected_before_publish(real_observations, tmp_path, problem, match):
    config = json.loads(CONFIG.read_text())
    if problem == "overlap":
        config["cell_ids"]["test"][0] = config["cell_ids"]["validation"][0]
    elif problem == "duplicate":
        config["cell_ids"]["test"][0] = config["cell_ids"]["test"][1]
    elif problem == "wrong_count":
        config["cell_ids"]["development"].pop()
    else:
        config["dataset_role"] = "VITO"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=match):
        prepare_real_split(path, real_observations, tmp_path / "output")
    assert not (tmp_path / "output/real_split").exists()


@pytest.mark.parametrize("problem,match", [
    ("missing_rpt", "405 unique"),
    ("duplicate_rpt", "405 unique"),
    ("source_drift", "registered report"),
    ("history_drift", "protocol history"),
    ("array_drift", "observation hash"),
])
def test_inconsistent_input_never_publishes_split(real_observations, tmp_path, problem, match):
    path = real_observations / "records.csv"
    with path.open() as handle:
        reader = csv.DictReader(handle)
        fields, rows = reader.fieldnames, list(reader)
    if problem == "missing_rpt":
        rows.pop()
    elif problem == "duplicate_rpt":
        rows[-1] = rows[0]
    elif problem == "source_drift":
        rows[0]["source_member"] = "D/D_wrong.csv"
    elif problem == "history_drift":
        row = next(r for r in rows if r["cell_id"] == "1" and r["nominal_checkpoint_cycles"] == "200")
        row["source_member"] = "DH/DH_1.csv"
        rp = real_observations / row["report"]
        report = json.loads(rp.read_text())
        report["source_member"] = row["source_member"]
        rp.write_text(json.dumps(report))
    else:
        (real_observations / "cell_1/rpt_100/observation_qv.npy").write_bytes(b"changed")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match=match):
        prepare_real_split(CONFIG, real_observations, tmp_path / "output")
    assert not (tmp_path / "output/real_split").exists()
    assert not list((tmp_path / "output").glob(".*staging*"))


def test_split_is_order_independent_and_existing_checkpoint_cannot_be_overwritten(real_observations, tmp_path):
    first = tmp_path / "first"
    prepare_real_split(CONFIG, real_observations, first)
    original = (first / "real_split/records.csv").read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        prepare_real_split(CONFIG, real_observations, first)
    assert (first / "real_split/records.csv").read_bytes() == original
    path = real_observations / "records.csv"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[0], *reversed(lines[1:])]) + "\n")
    prepare_real_split(CONFIG, real_observations, tmp_path / "second")
    assert (tmp_path / "second/real_split/records.csv").read_bytes() == original
