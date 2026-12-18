"""Freeze Joule cell-level evaluation assignments without copying observations."""

from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import combinations, product
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from data_processing.mj1_raw_qv import sha256, validate_output_root


CELL_COUNTS = {"development": 57, "validation": 12, "test": 12}
CHECKPOINTS = (100, 200, 300, 400, 500)


def _cell_owners(config):
    if config.get("experiment") != "SBI_0.1C" or config.get("dataset_role") != "Joule-adapted":
        raise ValueError("split requires SBI_0.1C Joule-adapted identities")
    ids = config.get("cell_ids", {})
    if config.get("cell_counts") != CELL_COUNTS or set(ids) != set(CELL_COUNTS):
        raise ValueError("invalid cell allocation: expected development/validation/test 57/12/12")
    owners = {}
    for name, count in CELL_COUNTS.items():
        if len(ids[name]) != count:
            raise ValueError("invalid cell allocation count")
        for cid in ids[name]:
            if type(cid) is not int or cid not in range(1, 82) or cid in owners:
                raise ValueError("invalid cell allocation: duplicate, overlapping or unknown cell")
            owners[cid] = name
    if set(owners) != set(range(1, 82)):
        raise ValueError("invalid cell allocation: missing cells")
    return owners


def _read_records(root, owners):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("experiment") != "SBI_0.1C" or manifest.get("dataset_role") != "Joule-adapted":
        raise ValueError("observations require SBI_0.1C Joule-adapted identities")
    with (root / "records.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(int(r["cell_id"]), int(r["nominal_checkpoint_cycles"])) for r in rows]
    expected = set(product(range(1, 82), CHECKPOINTS))
    if len(rows) != 405 or set(keys) != expected or len(set(keys)) != 405:
        raise ValueError("expected 405 unique cell/RPT records covering all five checkpoints")
    records, histories = [], {}
    for row in sorted(rows, key=lambda r: (int(r["cell_id"]), int(r["nominal_checkpoint_cycles"]))):
        cid, cycle = int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])
        relative = Path(f"cell_{cid}/rpt_{cycle}/report.json")
        if row["report"] != relative.as_posix():
            raise ValueError("registered report path does not match cell/RPT identity")
        path = root / relative
        report = json.loads(path.read_text())
        for field, value in (
            ("experiment", "SBI_0.1C"),
            ("dataset_role", "Joule-adapted"),
            ("cell_id", cid),
            ("nominal_checkpoint_cycles", cycle),
            ("source_member", row["source_member"]),
            ("status", row["status"]),
            ("quality_notes", json.loads(row["quality_notes"])),
        ):
            if report.get(field) != value:
                raise ValueError(f"registered report identity changed: {relative}: {field}")
        item = {
            "split": owners[cid],
            "cell_id": cid,
            "nominal_checkpoint_cycles": cycle,
            "source_member": report["source_member"],
            "source_sha256": report["source_sha256"],
            "status": report["status"],
            "quality_notes": json.dumps(report["quality_notes"]),
            "report": relative.as_posix(),
            "report_sha256": sha256(path),
            "observation": "",
            "observation_sha256": "",
            "rejection_reason": "",
        }
        observation = path.with_name("observation_qv.npy")
        if report["status"] == "encoded_not_inferred":
            if sha256(observation) != report["observation_sha256"]:
                raise ValueError(f"observation hash changed: {relative}")
            array = np.load(observation, allow_pickle=False)
            if array.shape != (100, 2) or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"invalid registered observation: {relative}")
            item.update(
                observation=observation.relative_to(root).as_posix(),
                observation_sha256=report["observation_sha256"],
            )
        elif report["status"] == "source_curve_not_encodable":
            if not report.get("error") or observation.exists():
                raise ValueError(f"inconsistent rejected source record: {relative}")
            item["rejection_reason"] = report["error"]
        else:
            raise ValueError(f"unexpected source encoding status: {relative}")
        if cycle == 500:
            histories[cid] = Path(item["source_member"]).parts[0]
        records.append(item)
    if set(histories.values()) != {"D" + "".join(s) for s in product("MDH", repeat=4)}:
        raise ValueError("protocol history must cover the 81 registered D + four-stage sequences")
    for row in records:
        prefix = histories[row["cell_id"]][: row["nominal_checkpoint_cycles"] // 100]
        if Path(row["source_member"]).parts[0] != prefix:
            raise ValueError("protocol history is inconsistent across a cell's RPT records")
    encoded = sum(r["status"] == "encoded_not_inferred" for r in records)
    if (manifest.get("record_count"), manifest.get("encoded_count"), manifest.get("not_encoded_count")) != (
        405,
        encoded,
        405 - encoded,
    ):
        raise ValueError("registered observation manifest counts changed")
    return records, histories


def _protocol_audit(owners, histories):
    stages, pairs = {}, {}
    for name, count in CELL_COUNTS.items():
        ids = [cid for cid in owners if owners[cid] == name]
        stages[name] = {}
        pairs[name] = {}
        for index, cycle in enumerate(CHECKPOINTS[1:], 1):
            counts = Counter(histories[cid][index] for cid in ids)
            if counts != {p: count // 3 for p in "MDH"}:
                raise ValueError("cell allocation does not balance each protocol stage")
            stages[name][str(cycle)] = dict(sorted(counts.items()))
        for a, b in combinations(range(1, 5), 2):
            counts = Counter(histories[cid][a] + histories[cid][b] for cid in ids)
            if set(counts) != {"".join(s) for s in product("MDH", repeat=2)}:
                raise ValueError("cell allocation does not cover all nine pairs for each stage pair")
            if name != "development" and set(counts.values()) != {1, 2}:
                raise ValueError("validation/test protocol pairs must each occur once or twice")
            pairs[name][f"{CHECKPOINTS[a]}_{CHECKPOINTS[b]}"] = dict(sorted(counts.items()))
    return stages, pairs


def _write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare_real_split(config_path, observation_root, output_root):
    """Publish frozen assignments, verified source references and a protocol audit."""
    config_path, root = Path(config_path), Path(observation_root)
    output = validate_output_root(output_root)
    target = output / "11d-splits"
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    config = json.loads(config_path.read_text())
    owners = _cell_owners(config)
    records, histories = _read_records(root, owners)
    stages, pairs = _protocol_audit(owners, histories)
    record_counts = {name: sum(r["split"] == name for r in records) for name in CELL_COUNTS}
    encoded_counts = {
        name: sum(r["split"] == name and r["status"] == "encoded_not_inferred" for r in records)
        for name in CELL_COUNTS
    }
    rejected_counts = {name: record_counts[name] - encoded_counts[name] for name in CELL_COUNTS}
    manifest = {
        "schema_version": 1,
        "experiment": "SBI_0.1C",
        "dataset_role": "Joule-adapted",
        "status": "real_cell_split_frozen_not_inferred",
        "split_version": config["split_version"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cell_counts": CELL_COUNTS,
        "record_counts": record_counts,
        "encoded_counts": encoded_counts,
        "rejected_counts": rejected_counts,
        "cell_ids": {name: sorted(cid for cid in owners if owners[cid] == name) for name in CELL_COUNTS},
        "stage_protocol_counts": stages,
        "stage_pair_protocol_counts": pairs,
        "split_config_sha256": sha256(config_path),
        "source_code_sha256": sha256(__file__),
        "input_manifest_sha256": sha256(root / "manifest.json"),
        "input_records_sha256": sha256(root / "records.csv"),
        "observation_root_relative_to_manifest": os.path.relpath(root.resolve(), target.resolve()),
        "selection": config["selection"],
        "limitations": config["limitations"],
        "external_blind_validation": False,
        "simulation_started": False,
        "training_started": False,
        "posterior_generated": False,
    }
    report = [
        "# SBI_0.1C frozen real-cell evaluation split",
        "",
        "Whole-cell development/validation/test assignments; all RPT records retained.",
        "",
        "| Split | Cells | Source records | Encoded | Rejected |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in CELL_COUNTS:
        report.append(
            f"| {name} | {CELL_COUNTS[name]} | {record_counts[name]} | {encoded_counts[name]} | {rejected_counts[name]} |"
        )
    report += [
        "",
        "Each variable stage is balanced M/D/H (19/4/4 per protocol by split).",
        "All six stage pairs cover all nine protocol combinations; each validation/test combination occurs once or twice.",
        "Full cell identities and stage/pair counts are stored in manifest.json; records.csv references the original observations.",
        "",
        "Limitations:",
        "",
    ]
    report += [f"- {item}" for item in config["limitations"]]
    report += ["", "No DFN solve, training or posterior sampling was performed."]
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".real_split_staging_", dir=output) as staging:
        stage = Path(staging)
        cells = [
            {"cell_id": cid, "split": owners[cid], "nominal_protocol_history": histories[cid]}
            for cid in sorted(owners)
        ]
        _write_csv(stage / "cells.csv", cells)
        _write_csv(stage / "records.csv", records)
        (stage / "report.md").write_text("\n".join(report) + "\n")
        manifest["files_sha256"] = {name: sha256(stage / name) for name in ("cells.csv", "records.csv", "report.md")}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if target.exists():
            raise FileExistsError(f"refusing to overwrite {target}")
        stage.rename(target)
    return manifest
