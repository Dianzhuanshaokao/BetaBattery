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
    (vis_dir / "sample.png").write_bytes(b"png")
    (vis_dir / "sample.json").write_text('{"ok": true}')

    index = build_sample_index(result_dir)

    assert index["total_valid_samples"] == 2
    assert index["shards"][0]["name"] == "shard_000.npz"
    assert index["shards"][0]["valid_samples"] == 2
    assert index["shards"][0]["theta"]["columns"] == 2
    assert index["shards"][0]["features"]["columns"] == 3
    assert index["visualizations"]["png"] == ["visualizations/sample.png"]
    assert index["visualizations"]["json"] == ["visualizations/sample.json"]


def test_write_result_index_creates_json_and_html(tmp_path):
    result_dir = tmp_path / "surrogate_calibration"
    (result_dir / "sample_shards").mkdir(parents=True)

    index = write_result_index(result_dir)
    html = render_index_html(index)

    assert (result_dir / "sample_index.json").exists()
    assert (result_dir / "index.html").exists()
    assert "BetaBattery Surrogate Results" in html
