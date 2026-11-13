from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import calibration.joule_mj1_endpoint_sbi_train as endpoint_train
from calibration.joule_mj1_endpoint_sbi_dataset import (
    CONDITION_FEATURE_NAMES,
    ENDPOINT_SBI_DATASET_STATUS,
    ENDPOINT_SBI_EXPERIMENT,
    EndpointSbiDataset,
)
from calibration.joule_mj1_endpoint_sbi_train import (
    ARTIFACT_NAMES,
    TRAINING_SCOPE,
    EndpointSbiPosterior,
    build_endpoint_estimator,
    build_endpoint_estimator_spec,
    load_registered_training_recipe,
    train_endpoint_posterior,
)
from calibration.joule_mj1_endpoint_sbi_training import (
    CONDITION_DIM,
    ENDPOINT_OBSERVATION_DIM,
    QV_OBSERVATION_DIM,
)
from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_prior import decode_parameters, domain_diagnostics


ROOT = Path(__file__).resolve().parents[1]
BASE_COORDINATES = np.asarray(
    [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
    dtype=np.float64,
)
TINY_BASE_SPEC = {
    "model": "nsf",
    "z_score_theta": "independent",
    "z_score_x": "none",
    "hidden_features": 8,
    "num_transforms": 2,
    "num_bins": 4,
    "embedding": {
        "kind": "fc",
        "input_dim": QV_OBSERVATION_DIM,
        "output_dim": 8,
        "num_layers": 2,
        "num_hiddens": 8,
    },
}
TINY_TRAINING = {
    "max_num_epochs": 2,
    "training_batch_size": 8,
    "learning_rate": 5e-4,
    "clip_max_norm": 21.0,
    "seed": 11,
    "device": "cpu",
}


@pytest.fixture(scope="module")
def prior_config():
    return load_config(ROOT / "configs/sbi_0p1c_prior.json")


def _theta(count: int) -> np.ndarray:
    rows = []
    for index in range(count):
        row = BASE_COORDINATES.copy()
        row[0] += 0.01 * index  # D_s_n log10; no effect on geometry/OCV
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def _observations(count: int) -> np.ndarray:
    q = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    v = np.linspace(0.95, 0.05, 100, dtype=np.float32)
    base = np.column_stack((q, v)).astype(np.float32)
    return np.stack([base + np.float32(0.001 * index) for index in range(count)]).astype(
        np.float32
    )


def _condition_features(count: int) -> np.ndarray:
    base = np.linspace(0.0, 1.0, CONDITION_DIM, dtype=np.float64)
    return np.asarray([base + index for index in range(count)], dtype=np.float64)


def _measured_qv() -> np.ndarray:
    q = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    v = np.linspace(1.0, 0.0, 100, dtype=np.float32)
    return np.column_stack((q, v)).astype(np.float32)


def _dataset(prior_config, *, count: int = 8, condition_features=None) -> EndpointSbiDataset:
    candidate_ids = np.arange(10, 10 + count, dtype=np.int64)
    theta = _theta(count)
    if condition_features is None:
        condition_features = _condition_features(count)
    train_count = 9 * count // 10
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=theta,
        physical_parameters=np.asarray(
            [decode_parameters(row, prior_config) for row in theta], dtype=np.float64
        ),
        parameter_names=tuple(
            parameter["name"] for parameter in prior_config["prior"]["parameters"]
        ),
        observations=_observations(count),
        condition_features=np.asarray(condition_features, dtype=np.float64),
        condition_feature_names=CONDITION_FEATURE_NAMES,
        native_condition={
            "cell_id": 1,
            "rpt_cycle": 200,
            "source_phase": "endpoint",
            "source_status": "checkpoint",
            "source_member": "synthetic",
        },
        measured_condition_qv=_measured_qv(),
        train_ids=candidate_ids[:train_count].copy(),
        validation_ids=candidate_ids[train_count:].copy(),
        attempts=tuple(
            {"candidate_id": int(candidate_id), "status": "completed"}
            for candidate_id in candidate_ids
        ),
        diagnostics=tuple({"row": index} for index in range(count)),
        metadata={
            "status": ENDPOINT_SBI_DATASET_STATUS,
            "experiment": ENDPOINT_SBI_EXPERIMENT,
            "parameter_names": [
                parameter["name"] for parameter in prior_config["prior"]["parameters"]
            ],
            "condition_feature_names": list(CONDITION_FEATURE_NAMES),
            "split": {
                "train_count": train_count,
                "validation_count": count - train_count,
                "ready_for_training": 0 < train_count < count,
            },
        },
    )


def _install_fake_train_flow(monkeypatch, captured: dict):
    """Replace the real trainer with a cheap closure that records the 224D inputs."""

    def fake_train_flow(spec, prior, theta, x, run, *, device, epochs=None, on_epoch=None):
        import torch

        from calibration.joule_mj1_endpoint_sbi_training import build_endpoint_network_builder

        captured["spec"] = spec
        captured["theta"] = np.array(theta, copy=True)
        captured["x"] = np.array(x, copy=True)
        captured["run"] = dict(run)
        captured["device"] = device
        captured["epochs"] = epochs
        builder = build_endpoint_network_builder(spec)
        theta_tensor = torch.as_tensor(theta, dtype=torch.float32)
        x_tensor = torch.as_tensor(x, dtype=torch.float32)
        network = builder(theta_tensor, x_tensor)
        losses = [0.5 + 0.01 * index for index in range(int(epochs))]
        steps_per_epoch = 1
        batch_size = min(int(run["training_batch_size"]), int(theta_tensor.shape[0]))
        if on_epoch is not None:
            for epoch in range(1, int(epochs) + 1):
                on_epoch(
                    {
                        "epoch": epoch,
                        "of": int(epochs),
                        "loss": losses[epoch - 1],
                        "elapsed_s": 0.0,
                        "optimizer_steps": epoch * steps_per_epoch,
                        "network": network,
                        "optimizer": None,
                    }
                )
        return network, losses, steps_per_epoch, batch_size

    monkeypatch.setattr(endpoint_train, "train_flow", fake_train_flow)


def _train(prior_config, tmp_path, monkeypatch, *, count: int = 8, **overrides):
    captured: dict = {}
    _install_fake_train_flow(monkeypatch, captured)
    dataset = overrides.pop("dataset", _dataset(prior_config, count=count))
    output = tmp_path / "endpoint_training"
    kwargs = dict(
        prior_config=prior_config,
        base_spec=TINY_BASE_SPEC,
        output_root=output,
        epochs=2,
        device="cpu",
        seed=7,
        training=TINY_TRAINING,
    )
    kwargs.update(overrides)
    report = train_endpoint_posterior(dataset, **kwargs)
    return dataset, output, captured, report


def test_trains_saves_and_records_metadata(prior_config, tmp_path, monkeypatch):
    dataset, output, captured, report = _train(prior_config, tmp_path, monkeypatch)

    # The 224D assembly reached the flow: 200D Q-V then 24D condition features.
    assert captured["x"].shape == (7, ENDPOINT_OBSERVATION_DIM) == (7, 224)
    assert captured["x"].dtype == np.float32
    assert captured["theta"].shape == (7, 11)
    assert captured["theta"].dtype == np.float32
    assert captured["spec"]["observation_dim"] == ENDPOINT_OBSERVATION_DIM
    assert captured["spec"]["embedding"]["input_dim"] == ENDPOINT_OBSERVATION_DIM
    assert captured["epochs"] == 2
    assert captured["device"] == "cpu"
    assert captured["run"]["seed"] == 7

    for name in ARTIFACT_NAMES:
        assert (output / name).is_file()
    spec = json.loads((output / "estimator_spec.json").read_text())
    assert spec["observation_dim"] == ENDPOINT_OBSERVATION_DIM
    assert spec["condition_dim"] == CONDITION_DIM == 24
    assert len(spec["sampling_bounds"]) == 11

    assert report["scope"] == TRAINING_SCOPE
    assert report["dataset_status"] == ENDPOINT_SBI_DATASET_STATUS
    assert report["dataset_experiment"] == ENDPOINT_SBI_EXPERIMENT
    assert report["candidate_count"] == 8
    assert report["train_count"] == 7
    assert report["validation_count"] == 1
    assert report["epochs"] == 2
    assert report["seed"] == 7
    assert report["device"] == "cpu"
    assert report["input_dim"] == ENDPOINT_OBSERVATION_DIM
    assert report["observation_dim"] == QV_OBSERVATION_DIM
    assert report["condition_dim"] == CONDITION_DIM
    assert "200D" in report["input_assembly"]
    assert "24D" in report["input_assembly"]
    assert report["condition_feature_nan_total"] == 0
    assert report["final_train_loss"] == pytest.approx(0.51)

    assert report["parameter_truth_available"] is False
    assert report["posterior_generated"] is True
    assert report["scientific_acceptance"] is False
    assert report["verdict_emitted"] is False
    assert report["acceptance_threshold"] is None
    assert report["measured_condition_qv_used_for_training"] is False

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["parameter_truth_available"] is False
    assert manifest["posterior_generated"] is True
    assert manifest["scientific_acceptance"] is False
    assert manifest["verdict_emitted"] is False
    assert manifest["dataset_status"] == ENDPOINT_SBI_DATASET_STATUS
    assert manifest["epochs"] == 2
    assert manifest["seed"] == 7
    assert manifest["device"] == "cpu"


def test_refuses_to_overwrite_an_existing_run_root(prior_config, tmp_path, monkeypatch):
    output = tmp_path / "endpoint_training"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    _install_fake_train_flow(monkeypatch, {})

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        train_endpoint_posterior(
            _dataset(prior_config),
            prior_config=prior_config,
            base_spec=TINY_BASE_SPEC,
            output_root=output,
            epochs=1,
            device="cpu",
            training=TINY_TRAINING,
        )
    assert sorted(path.name for path in output.iterdir()) == ["keep.txt"]


def test_trains_and_loads_a_200d_input_when_all_condition_columns_are_constant(
    prior_config, tmp_path, monkeypatch
):
    dataset = _dataset(
        prior_config,
        condition_features=np.zeros((8, CONDITION_DIM), dtype=np.float64),
    )
    dataset, output, captured, report = _train(
        prior_config, tmp_path, monkeypatch, dataset=dataset
    )

    assert captured["x"].shape == (7, QV_OBSERVATION_DIM)
    assert captured["spec"]["observation_dim"] == QV_OBSERVATION_DIM
    assert captured["spec"]["condition_dim"] == 0
    assert report["condition_dim"] == 0
    assert report["input_dim"] == QV_OBSERVATION_DIM

    posterior = EndpointSbiPosterior.load(output, prior_config, device="cpu")
    assert posterior.observation_dim == QV_OBSERVATION_DIM
    theta = dataset.sampling_coordinates[dataset.train_rows()][:3].astype(np.float32)
    x = dataset.observations[dataset.train_rows()][:3].reshape(3, QV_OBSERVATION_DIM)
    log_prob = posterior.estimator_log_prob(theta, x)
    assert tuple(log_prob.shape) == (3,)
    assert np.isfinite(log_prob.detach().numpy()).all()


def test_rejects_partially_missing_condition_features_without_filling(
    prior_config, tmp_path, monkeypatch
):
    features = _condition_features(8)
    features[0, 5] = np.nan
    dataset = _dataset(prior_config, condition_features=features)
    captured: dict = {}
    _install_fake_train_flow(monkeypatch, captured)

    with pytest.raises(ValueError, match="partially missing"):
        train_endpoint_posterior(
            dataset,
            prior_config=prior_config,
            base_spec=TINY_BASE_SPEC,
            output_root=tmp_path / "endpoint_training",
            epochs=1,
            device="cpu",
            training=TINY_TRAINING,
        )
    assert captured == {}
    assert not (tmp_path / "endpoint_training").exists()


def test_load_roundtrip_and_legacy_224d_width_validation(prior_config, tmp_path, monkeypatch):
    _, output, _, _ = _train(prior_config, tmp_path, monkeypatch)
    posterior = EndpointSbiPosterior.load(output, prior_config, device="cpu")
    assert posterior.observation_dim == ENDPOINT_OBSERVATION_DIM

    dataset = _dataset(prior_config)
    theta = dataset.sampling_coordinates[dataset.train_rows()][:3].astype(np.float32)
    x = np.concatenate(
        (
            dataset.observations[dataset.train_rows()][:3].reshape(3, QV_OBSERVATION_DIM),
            dataset.condition_features[dataset.train_rows()][:3].astype(np.float32),
        ),
        axis=1,
    )
    assert x.shape == (3, ENDPOINT_OBSERVATION_DIM)

    log_prob = posterior.estimator_log_prob(theta, x)
    assert tuple(log_prob.shape) == (3,)
    assert np.isfinite(log_prob.detach().numpy()).all()

    masked = posterior.log_prob(theta, x)
    assert tuple(masked.shape) == (3,)

    with pytest.raises(ValueError, match="224"):
        posterior.estimator_log_prob(theta, x[:, :QV_OBSERVATION_DIM])
    with pytest.raises(ValueError, match="224"):
        posterior.log_prob(theta, x[:, :QV_OBSERVATION_DIM])
    with pytest.raises(ValueError, match="explicit condition x"):
        posterior.sample()

    spec = json.loads((output / "estimator_spec.json").read_text())
    spec["observation_dim"] = QV_OBSERVATION_DIM
    broken = tmp_path / "broken_endpoint_training"
    broken.mkdir()
    (broken / "estimator.pt").write_bytes((output / "estimator.pt").read_bytes())
    (broken / "estimator_spec.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="observation_dim"):
        EndpointSbiPosterior.load(broken, prior_config, device="cpu")


def test_shared_full_native_388d_model_load_roundtrip(prior_config, tmp_path):
    import torch

    names = tuple(f"native_differential_state.state[{index}]" for index in range(188))
    units = tuple("1" for _ in names)
    blocks = [{"name": "native_differential_state", "start": 0, "stop": 188}]
    spec = build_endpoint_estimator_spec(
        TINY_BASE_SPEC,
        prior_config=prior_config,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema="full_native_endpoint_v1",
    )
    spec["condition_scaler"] = {
        "schema_version": 1,
        "condition_dimension": 188,
        "field_names": list(names),
        "field_units": list(units),
        "blocks": blocks,
        "mean": [0.0] * 188,
        "std": [1.0] * 188,
        "scale": [1.0] * 188,
        "constant_columns": [],
        "training_cell_ids": [8, 21, 33, 47, 60, 77],
        "layout_signature": {"schema_version": 1},
    }
    model_dir = tmp_path / "full_native_model"
    model_dir.mkdir()
    estimator = build_endpoint_estimator(spec, device="cpu")
    torch.save(estimator.state_dict(), model_dir / "estimator.pt")
    (model_dir / "estimator_spec.json").write_text(json.dumps(spec))

    posterior = EndpointSbiPosterior.load(model_dir, prior_config, device="cpu")
    theta = torch.as_tensor(np.stack([BASE_COORDINATES, BASE_COORDINATES]), dtype=torch.float32)
    x = torch.zeros((2, 388), dtype=torch.float32)
    log_prob = posterior.estimator_log_prob(theta, x)

    assert posterior.observation_dim == 388
    assert tuple(log_prob.shape) == (2,)
    assert torch.isfinite(log_prob).all()


def test_shared_full_native_388d_spec_loads_without_changing_theta_axis(
    prior_config, tmp_path
):
    import torch

    names = tuple(f"native_differential_state.state[{index}]" for index in range(188))
    units = tuple("1" for _ in names)
    blocks = ({"name": "native_differential_state", "start": 0, "stop": 188},)
    spec = build_endpoint_estimator_spec(
        TINY_BASE_SPEC,
        prior_config=prior_config,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema="full_native_endpoint_v1",
    )
    scaler = {
        "schema_version": 1,
        "condition_dimension": 188,
        "field_names": list(names),
        "field_units": list(units),
        "blocks": [dict(blocks[0])],
        "mean": [0.0] * 188,
        "std": [1.0] * 188,
        "scale": [1.0] * 188,
        "constant_columns": [],
        "training_cell_ids": [8, 21, 33, 47, 60, 77],
        "layout_signature": {},
    }
    spec["condition_scaler"] = scaler
    model_dir = tmp_path / "shared_full_native"
    model_dir.mkdir()
    estimator = build_endpoint_estimator(spec, device="cpu")
    torch.save(estimator.state_dict(), model_dir / "estimator.pt")
    (model_dir / "estimator_spec.json").write_text(json.dumps(spec))

    posterior = EndpointSbiPosterior.load(model_dir, prior_config, device="cpu")
    theta = torch.as_tensor(np.stack([BASE_COORDINATES, BASE_COORDINATES]), dtype=torch.float32)
    x = torch.zeros((2, 388), dtype=torch.float32)
    values = posterior.estimator_log_prob(theta, x)

    assert posterior.observation_dim == 388
    assert spec["condition_dim"] == 188
    assert tuple(values.shape) == (2,)
    assert torch.isfinite(values).all()


class _FakeEstimator:
    def __init__(self, device="cpu"):
        import torch

        self._parameter = torch.nn.Parameter(torch.zeros(1, device=device))

    def parameters(self):
        return iter([self._parameter])

    def log_prob(self, theta, x):
        import torch

        return torch.zeros((1, theta.shape[0]), dtype=torch.float32)


class _FakePosterior:
    """Stand-in for DirectPosterior that returns fixed, region-valid draws."""

    def __init__(self, draws: np.ndarray):
        import torch

        self.posterior_estimator = _FakeEstimator()
        self.prior = None
        self._draws = torch.as_tensor(draws, dtype=torch.float32)

    def sample_batched(self, sample_shape, x, **kwargs):
        import torch

        count = int(sample_shape[0])
        rows = x.shape[0]
        pool = self._draws.repeat((count // self._draws.shape[0]) + 1, 1)[:count]
        return pool.unsqueeze(1).repeat(1, rows, 1).to(torch.float32)


def test_sampler_draws_region_valid_theta_from_224d_conditions(prior_config):
    valid_row = BASE_COORDINATES.copy()
    assert domain_diagnostics(valid_row[None, :], prior_config)["valid"].all()
    draws = np.repeat(valid_row[None, :], 16, axis=0)
    posterior = EndpointSbiPosterior(_FakePosterior(draws), prior_config, device="cpu")

    x = _condition_features(2)
    x224 = np.concatenate((np.zeros((2, QV_OBSERVATION_DIM)), x), axis=1).astype(np.float32)

    batched = posterior.sample_batched((3,), x224)
    assert tuple(batched.shape) == (3, 2, 11)
    assert domain_diagnostics(
        batched.detach().numpy().reshape(-1, 11), prior_config
    )["valid"].all()

    single = posterior.sample(x=x224[:1])
    assert tuple(single.shape) == (11,)
    assert domain_diagnostics(single.detach().numpy()[None, :], prior_config)["valid"].all()

    with pytest.raises(ValueError, match="224"):
        posterior.sample_batched((3,), x224[:, :QV_OBSERVATION_DIM])


def test_registered_recipe_is_reused_read_only():
    recipe = load_registered_training_recipe()
    assert recipe["flow"]["embedding"]["input_dim"] == QV_OBSERVATION_DIM
    assert recipe["flow"]["z_score_x"] == "none"
    assert recipe["training"]["max_num_epochs"] == 200
    assert recipe["training"]["validation_fraction"] == 0
    assert set(recipe["training"]) >= set(TINY_TRAINING)


def test_default_recipe_comes_from_the_registered_training_block(
    prior_config, tmp_path, monkeypatch
):
    captured: dict = {}
    _install_fake_train_flow(monkeypatch, captured)
    report = train_endpoint_posterior(
        _dataset(prior_config),
        prior_config=prior_config,
        base_spec=TINY_BASE_SPEC,
        output_root=tmp_path / "endpoint_training_default",
        device="cpu",
        seed=3,
    )
    assert captured["epochs"] == 200
    assert captured["run"]["training_batch_size"] == 256
    assert report["epochs"] == 200
    assert report["epochs_planned"] == 200
    assert report["epochs_overridden"] is False


def test_one_real_training_epoch_and_load(prior_config, tmp_path):
    """Cheap end-to-end check: one genuine sbi epoch over the 224D input."""
    dataset = _dataset(prior_config)
    output = tmp_path / "endpoint_training_real"
    training = dict(TINY_TRAINING, max_num_epochs=1)
    report = train_endpoint_posterior(
        dataset,
        prior_config=prior_config,
        base_spec=TINY_BASE_SPEC,
        output_root=output,
        epochs=1,
        device="cpu",
        seed=0,
        training=training,
    )
    assert report["epochs"] == 1
    assert np.isfinite(report["final_train_loss"])

    posterior = EndpointSbiPosterior.load(output, prior_config, device="cpu")
    theta = dataset.sampling_coordinates[dataset.train_rows()][:2].astype(np.float32)
    x = np.concatenate(
        (
            dataset.observations[dataset.train_rows()][:2].reshape(2, QV_OBSERVATION_DIM),
            dataset.condition_features[dataset.train_rows()][:2].astype(np.float32),
        ),
        axis=1,
    )
    log_prob = posterior.estimator_log_prob(theta, x)
    assert tuple(log_prob.shape) == (2,)
    assert np.isfinite(log_prob.detach().numpy()).all()
