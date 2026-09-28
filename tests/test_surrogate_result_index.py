from pathlib import Path

import numpy as np

from calibration.surrogate_result_index import build_sample_index, render_index_html, write_result_index


def test_build_sample_index_summarizes_shards_and_visualizations(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    shard_dir = result_dir / "sample_shards"
    vis_dir = result_dir / "visualizations"
    shard_dir.mkdir(parents=True)
    vis_dir.mkdir()

    np.savez(
        shard_dir / "shard_000.npz",
        theta_train=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        x_train=np.asarray([[100.0, 0.02, 1.0], [90.0, 0.03, 2.0]]),
    )
    (vis_dir / "successful_sample_shard000_idx000.png").write_bytes(b"png")
    (vis_dir / "successful_sample_shard000_idx000.json").write_text('{"ok": true}')

    index = build_sample_index(result_dir)

    assert index["total_valid_samples"] == 2
    assert index["shards"][0]["name"] == "shard_000.npz"
    assert index["shards"][0]["valid_samples"] == 2
    assert index["shards"][0]["theta"]["columns"] == 2
    assert index["shards"][0]["features"]["columns"] == 3
    assert index["visualizations"]["png"] == ["visualizations/successful_sample_shard000_idx000.png"]
    assert index["visualizations"]["json"] == ["visualizations/successful_sample_shard000_idx000.json"]


def test_build_sample_index_filters_visualizations_to_existing_shards(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    shard_dir = result_dir / "sample_shards"
    vis_dir = result_dir / "visualizations"
    shard_dir.mkdir(parents=True)
    vis_dir.mkdir()

    np.savez(
        shard_dir / "shard_000.npz",
        theta_train=np.asarray([[1.0, 2.0]]),
        x_train=np.asarray([[100.0, 0.02, 1.0]]),
    )
    (vis_dir / "successful_sample_shard000_idx000.png").write_bytes(b"current")
    (vis_dir / "successful_sample_shard000_idx000.json").write_text('{"current": true}')
    (vis_dir / "successful_sample_shard002_idx000.png").write_bytes(b"stale")
    (vis_dir / "successful_sample_shard002_idx000.json").write_text('{"stale": true}')

    index = build_sample_index(result_dir)

    assert index["visualizations"]["png"] == ["visualizations/successful_sample_shard000_idx000.png"]
    assert index["visualizations"]["json"] == ["visualizations/successful_sample_shard000_idx000.json"]
    assert index["shards"][0]["visualizations"]["png"] == ["visualizations/successful_sample_shard000_idx000.png"]
    assert index["shards"][0]["visualizations"]["json"] == ["visualizations/successful_sample_shard000_idx000.json"]


def test_build_sample_index_includes_each_successful_sample(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    shard_dir = result_dir / "sample_shards"
    shard_dir.mkdir(parents=True)

    np.savez(
        shard_dir / "shard_000.npz",
        theta_train=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        x_train=np.asarray([[100.0, 0.02, 1.0], [90.0, 0.03, 2.0]]),
    )

    index = build_sample_index(result_dir)
    html = render_index_html(index)

    assert [sample["index"] for sample in index["shards"][0]["samples"]] == [0, 1]
    assert index["shards"][0]["samples"][0]["theta"] == [1.0, 2.0]
    assert index["shards"][0]["samples"][1]["features"] == [90.0, 0.03, 2.0]
    assert "Sample Details" in html


def test_build_sample_index_labels_five_feature_checkpoint_contract(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    shard_dir = result_dir / "sample_shards"
    shard_dir.mkdir(parents=True)

    np.savez(
        shard_dir / "shard_000.npz",
        theta_train=np.asarray([[1.0, 2.0]]),
        x_train=np.asarray(
            [[100.0, 0.03, 1.0, 2.0, 3.0, 95.0, 0.04, 4.0, 5.0, 6.0]]
        ),
    )

    index = build_sample_index(result_dir)

    assert index["shards"][0]["features"]["names"] == [
        "cp000_soh_pct",
        "cp000_resistance_ohm",
        "cp000_lli_pct",
        "cp000_lam_ne_pct",
        "cp000_lam_pe_pct",
        "cp001_soh_pct",
        "cp001_resistance_ohm",
        "cp001_lli_pct",
        "cp001_lam_ne_pct",
        "cp001_lam_pe_pct",
    ]


def test_write_result_index_creates_json_and_html(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    (result_dir / "sample_shards").mkdir(parents=True)

    index = write_result_index(result_dir)
    html = render_index_html(index)

    assert (result_dir / "sample_index.json").exists()
    assert (result_dir / "index.html").exists()
    assert "BetaBattery Surrogate Results" in html
