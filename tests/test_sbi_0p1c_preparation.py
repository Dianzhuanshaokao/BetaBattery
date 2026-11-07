import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from calibration.sbi_0p1c_observation import prepare_observations


CONFIG = Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c.json"


def test_preparation_encodes_valid_qv_and_keeps_incomplete_record(tmp_path):
    extracted = tmp_path / "extracted"
    intake = tmp_path / "inputs"
    extracted.mkdir()
    intake.mkdir()
    rows = []
    for cell_id, q in ((1, [0, 1500, 3100]), (67, [148, 3200, 0])):
        relative = f"D/D_{cell_id}.csv"
        path = extracted / relative
        path.parent.mkdir(exist_ok=True)
        pd.DataFrame({"0": q, "1": [4.2, 3.5, 2.5]}).to_csv(path)
        rows.append({"source_member": relative, "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "cell_id": cell_id, "nominal_checkpoint_cycles": 100,
                     "quality_notes": json.dumps(["retention_counter_mismatch"] if cell_id == 1 else ["capacity_reset"])})
    pd.DataFrame(rows).to_csv(intake / "records.csv", index=False)
    (intake / "manifest.json").write_text(json.dumps({
        "record_count": 2, "records_sha256": hashlib.sha256((intake / "records.csv").read_bytes()).hexdigest()}))

    manifest = prepare_observations(CONFIG, intake, extracted, tmp_path / "data/LG_MJ1")

    assert manifest["record_count"] == 2
    assert manifest["encoded_count"] == 1
    assert manifest["not_encoded_count"] == 1
    assert manifest["training_started"] is False
    path = tmp_path / "data/LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy"
    observation = np.load(path)
    assert observation.shape == (100, 2)
    assert observation[-1, 0] == np.float32(3.1 / 3.5)
    rejected = tmp_path / "data/LG_MJ1/observations/cell_67/rpt_100/report.json"
    assert json.loads(rejected.read_text())["status"] == "source_curve_not_encodable"
    assert not (rejected.parent / "observation_qv.npy").exists()
