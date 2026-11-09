import json
from pathlib import Path

import numpy as np
import pytest

from calibration.joule_mj1_7d_interval_model import (
    IntervalFeatureScaler,
    IntervalPosterior,
    build_interval_network_builder,
    load_interval_dataset,
    load_interval_posterior,
    predict_interval_posterior,
    save_interval_model_artifact,
    summarize_simulated_endpoint_11d,
)
from calibration import joule_mj1_7d_interval_dataset as interval_dataset_writer
from scripts.joule_mj1_7d_interval_campaign import _write_dataset as write_campaign_dataset


def _write_dataset(root, *, leaked_cell=False):
    root.mkdir(parents=True, exist_ok=True)
    cell_id = np.repeat(np.arange(1, 7), 2)
    split = np.repeat(
        np.array(["development", "development", "development", "validation", "test", "test"]),
        2,
    )
    if leaked_cell:
        split[1] = "validation"
    rows = len(cell_id)
    feature_names = [f"feature_{index}" for index in range(4)]
    np.savez_compressed(
        root / "dataset.npz",
        theta_log10=np.arange(rows * 7, dtype=np.float32).reshape(rows, 7),
        x=np.arange(rows * 4, dtype=np.float32).reshape(rows, 4),
        cell_id=cell_id,
        start_rpt_cycle=np.tile(np.array([200, 300]), 6),
        end_rpt_cycle=np.tile(np.array([300, 400]), 6),
        split=split,
    )
    (root / "interval_index.json").write_text(
        json.dumps({"feature_names": feature_names}), encoding="utf-8"
    )
    return root / "dataset.npz"


def test_load_interval_dataset_checks_shapes_features_and_cell_splits(tmp_path):
    dataset_path = _write_dataset(tmp_path / "valid")

    dataset = load_interval_dataset(dataset_path)

    assert dataset.theta_log10.shape == (12, 7)
    assert dataset.x.shape == (12, 4)
    assert dataset.feature_names == tuple(f"feature_{index}" for index in range(4))
    assert dataset.rows_for("development").size == 6
    assert dataset.rows_for("validation").size == 2
    assert dataset.rows_for("test").size == 4


def test_load_interval_dataset_rejects_cell_crossing_splits(tmp_path):
    dataset_path = _write_dataset(tmp_path / "leaked", leaked_cell=True)

    with pytest.raises(ValueError, match="cell_id.*multiple split"):
        load_interval_dataset(dataset_path)


def test_campaign_writer_dataset_loads_with_authoritative_interval_index(tmp_path):
    observation_root = tmp_path / "observations"
    index = {
        "schema_version": 1,
        "feature_dimension": interval_dataset_writer.FEATURE_DIMENSION,
        "feature_names": list(interval_dataset_writer.FEATURE_NAMES),
        "qv_encoding": {
            "shape": [100, 2],
            "channels": ["q_ah_over_3p5", "v_minus_2p5_over_1p7"],
            "flatten_order": "row-major interleaved [Q0,V0,Q1,V1,...]",
            "source_scale": ["Q_Ah/3.5", "(V_V-2.5)/1.7"],
        },
        "eleven_d_coordinates": {
            "names": list(interval_dataset_writer.ELEVEN_D_COORDINATE_NAMES),
            "log10": list(interval_dataset_writer.ELEVEN_D_LOG10),
        },
        "protocol_parameter_names": list(interval_dataset_writer.PROTOCOL_PARAMETER_NAMES),
        "expected_keys": [],
        "intervals": [],
    }
    candidates = []
    for cell_id, split, start_cycle in (
        (1, "development", 100),
        (2, "validation", 200),
        (3, "test", 300),
    ):
        end_cycle = start_cycle + 100
        relative_qv = Path(f"cell_{cell_id}") / f"rpt_{start_cycle}"
        qv_path = observation_root / relative_qv / "observation_qv.npy"
        qv_path.parent.mkdir(parents=True)
        qv = np.column_stack((np.linspace(0, 1, 100), np.linspace(1, 0, 100))).astype(np.float32)
        np.save(qv_path, qv)
        initial_11d = np.linspace(0.1, 1.1, 11)
        index["expected_keys"].append([cell_id, start_cycle, end_cycle])
        index["intervals"].append({
            "cell_id": cell_id,
            "start_rpt_cycle": start_cycle,
            "end_rpt_cycle": end_cycle,
            "split": split,
            "status": "ready",
            "failure_reason": None,
            "candidates": [],
            "protocol": interval_dataset_writer.interval_protocol("DMMMM", start_cycle),
            "initial_11d": {
                "sampling_coordinates": initial_11d.tolist(),
                "source": "posterior_summary_mean_at_start_rpt",
            },
            "start_observation": {
                "report": (relative_qv / "report.json").as_posix(),
                "capacity_ah": 3.2,
            },
            "protocol_history": "DMMMM",
            "protocol_code": "M",
        })
        candidates.append({
            "candidate_id": cell_id * 10,
            "cell_id": cell_id,
            "start_rpt_cycle": start_cycle,
            "end_rpt_cycle": end_cycle,
            "status": "completed",
            "output_dir": f"cell_{cell_id}/candidate_{cell_id * 10}",
            "failure_reason": None,
            "theta_log10": [-18.0, -4.2, -7.0, -10.0, -17.0, -8.0, -24.0],
            "initial_11d_source": "posterior_summary_mean_at_start_rpt",
            "simulated_end_qv": qv,
            "simulated_end_capacity_ah": 3.1,
            "simulated_end_11d_coordinates": (initial_11d + 0.01).tolist(),
            "simulated_end_11d_source": "caller_supplied_simulation",
            "split": split,
        })

    updated, arrays = interval_dataset_writer.collect_interval_candidates(
        index, candidates, observation_root=observation_root
    )
    campaign_dir = tmp_path / "campaign"
    dataset_path = campaign_dir / "dataset.npz"
    write_campaign_dataset(dataset_path, arrays, overwrite=False)
    index_path = campaign_dir / "interval_index.json"
    interval_dataset_writer.write_interval_index(index_path, updated)

    dataset = load_interval_dataset(dataset_path)

    assert dataset.x.shape == (3, 433)
    assert dataset.feature_names == interval_dataset_writer.FEATURE_NAMES
    assert dataset.split.tolist() == ["development", "validation", "test"]
    assert dataset.start_rpt_cycle.tolist() == [100, 200, 300]


def test_scaler_fits_development_rows_only_and_handles_constant_features():
    values = np.array(
        [[0.0, 8.0], [2.0, 8.0], [100.0, 8.0]], dtype=np.float64
    )

    scaler = IntervalFeatureScaler.fit(values[:2], ("varying", "constant"))
    transformed = scaler.transform(values)

    np.testing.assert_allclose(scaler.mean, [1.0, 8.0])
    np.testing.assert_allclose(scaler.scale, [1.0, 1.0])
    np.testing.assert_allclose(transformed[:2].mean(axis=0), [0.0, 0.0])
    np.testing.assert_allclose(transformed[:2].std(axis=0), [1.0, 0.0])
    assert transformed[2, 0] == pytest.approx(99.0)


class _FakePosterior:
    def sample(self, sample_shape, *, x):
        count = int(sample_shape[0])
        offset = float(x[0, 0])
        return np.tile(np.arange(7, dtype=np.float32), (count, 1)) + offset

    def log_prob(self, theta, *, x):
        return np.full((len(theta),), float(x[0, 0]), dtype=np.float32)


def test_interval_posterior_keeps_draw_axis_and_mean_is_diagnostic():
    scaler = IntervalFeatureScaler(
        feature_names=("a", "b"),
        mean=np.array([1.0, 0.0]),
        scale=np.array([2.0, 1.0]),
    )
    posterior = IntervalPosterior(_FakePosterior(), scaler, device="cpu")

    result = predict_interval_posterior(
        posterior,
        np.array([[3.0, 0.5], [5.0, -0.5]], dtype=np.float32),
        num_samples=3,
    )

    assert result["samples"].shape == (2, 3, 7)
    assert result["posterior_mean"].shape == (2, 7)
    assert result["posterior_mean_role"] == "diagnostic_summary_only"
    np.testing.assert_allclose(result["samples"][0, :, 0], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(result["samples"][1, :, 0], [2.0, 2.0, 2.0])
    assert posterior.log_prob(np.zeros((2, 7)), np.array([3.0, 0.5])).shape == (2,)


def test_registered_network_builds_for_manifest_sized_input():
    import torch

    builder = build_interval_network_builder(433)
    theta = torch.linspace(-1.0, 1.0, 21, dtype=torch.float32).reshape(3, 7)
    x = torch.linspace(-2.0, 2.0, 3 * 433, dtype=torch.float32).reshape(3, 433)

    network = builder(theta, x)
    values = network.log_prob(theta, x)

    assert values.shape == (1, 3)
    assert torch.isfinite(values).all()
    with pytest.raises(ValueError, match="standardized x"):
        builder(theta, torch.zeros(3, 432))


def test_interval_artifact_rebuilds_dynamic_network_and_scaler(tmp_path):
    import torch

    from calibration.joule_mj1_7d_interval_model import _effective_network_recipe

    builder = build_interval_network_builder(4)
    theta = torch.linspace(-1.0, 1.0, 28, dtype=torch.float32).reshape(4, 7)
    x = torch.linspace(-2.0, 2.0, 16, dtype=torch.float32).reshape(4, 4)
    network = builder(theta, x)
    scaler = IntervalFeatureScaler(
        tuple(f"feature_{index}" for index in range(4)),
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.ones(4),
    )
    block = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/joule_mj1_7d_posterior.json").read_text()
    )["interval_model"]
    metadata = {
        "schema_version": 1,
        "artifact_type": "joule_mj1_7d_shared_interval_posterior",
        "status": "trained",
        "feature_names": list(scaler.feature_names),
        "feature_count": 4,
        "network_recipe": _effective_network_recipe(block, 4),
        "training_hyperparameters": {"seed": 1106},
    }

    save_interval_model_artifact(
        tmp_path / "artifact",
        estimator=network,
        scaler=scaler,
        construction_theta=theta.numpy(),
        construction_x=x.numpy(),
        metadata=metadata,
    )
    loaded = load_interval_posterior(tmp_path / "artifact", device="cpu")

    assert loaded.scaler.feature_names == scaler.feature_names
    np.testing.assert_allclose(loaded.scaler.mean, scaler.mean)
    np.testing.assert_allclose(loaded.scaler.scale, scaler.scale)
    with torch.no_grad():
        expected = network.log_prob(theta[:2], x[:2]).reshape(-1).numpy()
        reconstructed = loaded.posterior.posterior_estimator.log_prob(
            theta[:2], x[:2]
        ).reshape(-1).numpy()
    np.testing.assert_allclose(reconstructed, expected, rtol=1e-5, atol=1e-5)


def test_simulated_endpoint_11d_summary_uses_registered_draw_mean_and_population_std():
    import torch

    class FakeSbiPosterior:
        device = torch.device("cpu")

        def __init__(self):
            self.condition = None
            self.sample_shape = None

        def sample_batched(self, sample_shape, x):
            self.sample_shape = tuple(sample_shape)
            self.condition = x.detach().cpu().numpy()
            sample_count = sample_shape[0]
            offset = torch.arange(11, dtype=torch.float32).reshape(1, 1, 11) + 100.0
            variation = torch.arange(sample_count, dtype=torch.float32).reshape(sample_count, 1, 1)
            return offset + variation

    posterior = FakeSbiPosterior()
    qv = np.column_stack((np.linspace(0, 1, 100), np.linspace(1, 0, 100))).astype(np.float32)

    summary = summarize_simulated_endpoint_11d(posterior, qv)

    assert posterior.sample_shape == (1000,)
    assert posterior.condition.shape == (1, 200)
    np.testing.assert_array_equal(posterior.condition[0], qv.reshape(-1))
    np.testing.assert_allclose(summary["coordinates"], 100 + np.arange(11) + 499.5)
    np.testing.assert_allclose(summary["std"], np.std(np.arange(1000), ddof=0))
    assert summary["sample_count"] == 1000
    assert summary["coordinate_space"] == "registered_sbi_sampling_coordinates"
    assert summary["summary_statistic"] == "arithmetic_sample_mean"


def test_simulated_endpoint_11d_summary_rejects_incomplete_curve_or_bad_draw_shape():
    import torch

    class BadPosterior:
        device = torch.device("cpu")

        def sample_batched(self, sample_shape, x):
            return torch.zeros(1, 7)

    with pytest.raises(ValueError, match=r"encoded \(100, 2\)"):
        summarize_simulated_endpoint_11d(BadPosterior(), np.zeros((99, 2)))
    with pytest.raises(ValueError, match=r"shape \(samples, 1, 11\)"):
        summarize_simulated_endpoint_11d(BadPosterior(), np.zeros((100, 2)))
