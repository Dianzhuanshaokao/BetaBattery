"""Validation report handling for completed and solver-incomplete draws."""

import json

import numpy as np

from scripts import joule_mj1_7d_interval_validate as validate


def test_validation_counts_only_completed_draws_in_error_criterion(tmp_path, monkeypatch):
    selection = {
        "draws": [
            {"candidate_id": 1, "selection": "test", "seven_d_log10": [0.0] * 7},
            {"candidate_id": 2, "selection": "test", "seven_d_log10": [0.0] * 7},
        ]
    }
    selection_path = tmp_path / "selection.json"
    selection_path.write_text(json.dumps(selection), encoding="utf-8")
    output = tmp_path / "report.json"

    def fake_model(directory, cycle, points=100):
        if directory.name == "candidate_2":
            raise FileNotFoundError("missing rpt500")
        return np.zeros(points), 3.0

    monkeypatch.setattr(validate, "candidate_rpt_qv", fake_model)
    monkeypatch.setattr(validate, "real_rpt_qv", lambda *args, **kwargs: (np.zeros(100), 3.0))
    status = validate.main([
        "--forward-root", str(tmp_path),
        "--selection", str(selection_path),
        "--observation-root", str(tmp_path),
        "--output", str(output),
    ])
    assert status == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["completed_draw_ids"] == [1]
    assert report["incomplete_draw_ids"] == [2]
    assert report["all_completed_draws_pass"] is True
    assert report["all_selected_draws_completed"] is False
    assert report["p2d_closed_loop_validated"] is True
