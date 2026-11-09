"""Tests for inference-only query rows, draw export and validation overlays."""

import json
from pathlib import Path

import numpy as np

from calibration.joule_mj1_7d_interval_dataset import FEATURE_NAMES, encode_interval_features
from calibration.joule_mj1_7d_interval_validation import build_interval_query_features


def _write_query_sources(tmp_path):
    data_root = tmp_path / "data"
    observation_root = data_root / "LG_MJ1" / "observations"
    results_root = tmp_path / "results"
    for cycle in (100, 200):
        cell_dir = observation_root / "cell_1" / f"rpt_{cycle}"
        cell_dir.mkdir(parents=True)
        (cell_dir / "report.json").write_text("{}", encoding="utf-8")
        q = np.linspace(0, 1, 100, dtype=np.float32)
        v = np.linspace(1.0, 0.0, 100, dtype=np.float32)
        np.save(cell_dir / "observation_qv.npy", np.column_stack((q, v)))
    observation_root.mkdir(parents=True, exist_ok=True)
    (observation_root / "records.csv").write_text(
        "cell_id,nominal_checkpoint_cycles,status,source_member\n"
        "1,100,encoded_not_inferred,D/D_1.csv\n"
        "1,200,encoded_not_inferred,DM/DM_1.csv\n",
        encoding="utf-8",
    )
    summary_path = results_root / "11D" / "closed_loop" / "posterior_summary.npz"
    summary_path.parent.mkdir(parents=True)
    np.savez_compressed(
        summary_path,
        index=np.array([0, 1], dtype=np.int64),
        posterior_mean=np.stack((np.arange(11), np.arange(11) + 10)).astype(np.float64),
    )
    protocol = {"numeric_parameters": [0.5, 3.8, 0.1, 0.5, 4.2, 0.05, 1.0, 2.5, 0.1]}
    index = {
        "expected_keys": [[1, 100, 200], [2, 100, 200], [67, 100, 200]],
        "feature_names": list(FEATURE_NAMES),
        "intervals": [
            {
                "cell_id": 1, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
                "status": "ready", "split": "development", "protocol": protocol,
                "protocol_history": "DMMMM", "protocol_code": "D",
                "initial_11d": {"sampling_coordinates": list(range(11)), "source": "start posterior"},
                "start_observation": {
                    "report": "cell_1/rpt_100/report.json", "capacity_ah": 3.4,
                    "source_member": "D/D_1.csv",
                },
                "observed_end_observation": {
                    "report": "cell_1/rpt_200/report.json", "capacity_ah": 3.2,
                    "source_member": "DM/DM_1.csv",
                },
            },
            {
                "cell_id": 2, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
                "status": "ready", "split": "validation", "protocol": protocol,
                "protocol_history": "MDDHH", "protocol_code": "D",
                "initial_11d": {"sampling_coordinates": list(range(11)), "source": "start posterior"},
                "start_observation": {
                    "report": "cell_2/rpt_100/report.json", "capacity_ah": 3.4,
                    "source_member": "M/M_2.csv",
                },
                "observed_end_observation": {
                    "report": "cell_2/rpt_200/report.json", "capacity_ah": 3.2,
                    "source_member": "MD/MD_2.csv",
                },
            },
            {
                "cell_id": 67, "start_rpt_cycle": 100, "end_rpt_cycle": 200,
                "status": "excluded", "failure_reason": "capacity_reset; no start 11D",
            },
        ],
    }
    index_path = tmp_path / "interval_index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    return data_root, results_root, index_path, index


def test_query_features_use_observed_endpoints_and_keep_all_expected_keys(tmp_path):
    data_root, results_root, index_path, index = _write_query_sources(tmp_path)

    features, manifest = build_interval_query_features(
        index_path=index_path,
        data_root=data_root,
        results_root=results_root,
    )

    assert features.shape == (1, 433)
    assert manifest["expected_keys"] == index["expected_keys"]
    assert manifest["training_rows"] is False
    assert manifest["row_order"][0]["query_row"] == 0
    assert manifest["row_order"][0]["feature_source"] == (
        "observed_endpoint_qv_capacity_11d_and_protocol"
    )
    unavailable = {
        (row["cell_id"], row["start_rpt_cycle"], row["end_rpt_cycle"]): row
        for row in manifest["unavailable_keys"]
    }
    assert unavailable[(67, 100, 200)]["status"] == "excluded"
    assert unavailable[(67, 100, 200)]["failure_reason"] == "capacity_reset; no start 11D"
    assert unavailable[(2, 100, 200)]["status"] == "invalid_query"

    start_qv = np.load(data_root / "LG_MJ1/observations/cell_1/rpt_100/observation_qv.npy")
    end_qv = np.load(data_root / "LG_MJ1/observations/cell_1/rpt_200/observation_qv.npy")
    expected = encode_interval_features(
        start_qv=start_qv,
        simulated_end_qv=end_qv,
        start_capacity_ah=3.4,
        simulated_end_capacity_ah=3.2,
        start_11d_coordinates=np.arange(11),
        simulated_end_11d_coordinates=np.arange(11) + 10,
        protocol=index["intervals"][0]["protocol"],
    )
    np.testing.assert_array_equal(features[0], expected)


def test_closed_loop_cli_exports_draw_zero_spec_and_validation_overlay(tmp_path, monkeypatch):
    from calibration import joule_mj1_7d_interval as qv_module
    from calibration import joule_mj1_7d_interval_validation as validation
    from scripts import joule_mj1_7d_interval_closed_loop as closed_loop
    from scripts import joule_mj1_7d_interval_validate as validate_cli

    data_root, results_root, index_path, index = _write_query_sources(tmp_path)
    query_dir = tmp_path / "queries"
    assert closed_loop.main([
        "query", "--index", str(index_path),
        "--data-root", str(data_root), "--results-root", str(results_root),
        "--output-dir", str(query_dir),
    ]) == 0
    features_path = query_dir / "features.npy"
    manifest_path = query_dir / "query_manifest.json"
    query_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert query_manifest["row_order"][0]["cell_id"] == 1

    posterior_draws = tmp_path / "posterior_draws.npz"
    samples = np.stack((np.arange(7), np.arange(7) + 100)).astype(np.float64)[None, :, :]
    np.savez_compressed(
        posterior_draws,
        samples=samples,
        posterior_mean=np.full((1, 7), 999.0),
        feature_names=np.asarray(FEATURE_NAMES, dtype="U"),
    )
    posterior_draws.with_suffix(".json").write_text(
        json.dumps({"artifact_dir": "model/7D/interval_model"}), encoding="utf-8",
    )
    candidate_root = tmp_path / "posterior_candidates"
    selected_dir = tmp_path / "selected"
    assert closed_loop.main([
        "select-draws",
        "--query-manifest", str(manifest_path),
        "--features", str(features_path),
        "--posterior-draws", str(posterior_draws),
        "--all-queryable",
        "--candidate-root", str(candidate_root),
        "--output-dir", str(selected_dir),
    ]) == 0

    overlay_path = selected_dir / "selected_draws.json"
    overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    assert overlay["draw_index"] == 0
    assert overlay["selection_scope"] == "all_queryable_keys"
    assert overlay["expected_keys"] == index["expected_keys"]
    assert len(overlay["selected_draws"]) == 1
    unavailable_by_key = {
        (row["cell_id"], row["start_rpt_cycle"], row["end_rpt_cycle"]): row
        for row in overlay["unavailable_draws"]
    }
    assert unavailable_by_key[(67, 100, 200)]["status"] == "excluded"
    assert unavailable_by_key[(2, 100, 200)]["status"] == "invalid_query"
    selected = overlay["selected_draws"][0]
    np.testing.assert_array_equal(selected["theta_log10"], samples[0, 0])
    assert selected["candidate_id"] == 0
    assert selected["forward_dir"] == "cell_1/rpt_100_200/candidate_0000"
    spec = json.loads(Path(selected["candidate_spec_path"]).read_text(encoding="utf-8"))
    np.testing.assert_array_equal(spec["theta_log10"], samples[0, 0])
    assert spec["theta_log10"] != [999.0] * 7
    assert spec["task_id"] == selected["task_id"] == selected["query_row"]
    assert spec["draw_index"] == 0
    assert spec["candidate_within_interval"] == 0
    assert spec["candidate_role"] == "posterior_validation_draw"
    assert spec["split"] == "development"
    assert not candidate_root.exists()

    index["intervals"][0]["forward_dir"] = "stale-training-forward"
    index["intervals"][1]["forward_dir"] = "stale-training-forward-2"
    index["intervals"][2]["forward_dir"] = "stale-excluded-forward"
    original_index = json.dumps(index, sort_keys=True)
    index_path.write_text(json.dumps(index), encoding="utf-8")
    monkeypatch.setattr(validation, "_read_batch_qv", lambda *_args, **_kwargs: (
        np.linspace(4.2, 2.5, 100), 3.2,
        {"shared_boundary_count": 1, "boundary_q_delta_ah": [-8.88e-16],
         "max_abs_roundoff_ah": 8.88e-16, "tolerance_ah": 1e-12},
    ))
    monkeypatch.setattr(qv_module, "real_rpt_qv", lambda *_args, **_kwargs: (
        np.linspace(4.2, 2.5, 100), 3.2,
    ))
    monkeypatch.setattr(validate_cli, "load_interval_validation_config", lambda _path: {
        "thresholds": {"qv_rmse_v_max": 0.03, "capacity_relative_error_max": 0.10},
    })
    report_path = tmp_path / "validation.json"
    assert validate_cli.main([
        "--index", str(index_path), "--selection", str(overlay_path),
        "--output", str(report_path),
    ]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report_by_key = {
        (row["cell_id"], row["start_rpt_cycle"], row["end_rpt_cycle"]): row
        for row in report["intervals"]
    }
    assert report_by_key[(1, 100, 200)]["status"] == "completed"
    assert report_by_key[(1, 100, 200)]["selected_draw_index"] == 0
    assert report_by_key[(1, 100, 200)]["selected_candidate_id"] == 0
    assert report_by_key[(2, 100, 200)]["status"] == "missing"
    assert report_by_key[(67, 100, 200)]["status"] == "excluded"
    assert report["expected_count"] == 3
    assert report["all_cells_intervals_complete"] is False
    assert json.dumps(json.loads(index_path.read_text(encoding="utf-8")), sort_keys=True) == original_index
