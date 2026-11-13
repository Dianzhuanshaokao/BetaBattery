from __future__ import annotations

import copy
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from calibration.joule_mj1_endpoint_sbi_dataset import (
    CONDITION_FEATURE_NAMES,
    ENDPOINT_SBI_DATASET_STATUS,
    ENDPOINT_SBI_EXPERIMENT,
    EndpointSbiDataset,
)
from calibration.joule_mj1_endpoint_sbi_training import (
    ENDPOINT_OBSERVATION_DIM,
    QV_OBSERVATION_DIM,
    SBI_0P1C_200D_DATASET_STATUS,
    build_endpoint_network_builder,
    build_endpoint_network_spec,
    build_endpoint_training_inputs,
)
from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_prior import decode_parameters


ROOT = Path(__file__).resolve().parents[1]
CONDITION_DIM = len(CONDITION_FEATURE_NAMES)
BASE_COORDINATES = np.asarray(
    [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
    dtype=np.float64,
)


@pytest.fixture(scope="module")
def prior_config():
    return load_config(ROOT / "configs/sbi_0p1c_prior.json")


def _theta(count: int) -> np.ndarray:
    """Four registered 11D coordinates inside the joint physical domain."""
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


def _dataset(
    prior_config,
    *,
    count: int = 4,
    theta=None,
    physical_parameters=None,
    observations=None,
    condition_features=None,
    condition_feature_names=None,
    train_count=None,
):
    candidate_ids = np.arange(10, 10 + count, dtype=np.int64)
    theta = _theta(count) if theta is None else np.asarray(theta, dtype=np.float64)
    if physical_parameters is None:
        physical_parameters = np.asarray(
            [decode_parameters(row, prior_config) for row in theta], dtype=np.float64
        )
    if observations is None:
        observations = _observations(count)
    if condition_features is None:
        condition_features = _condition_features(count)
    if condition_feature_names is None:
        condition_feature_names = CONDITION_FEATURE_NAMES
    if train_count is None:
        train_count = 9 * count // 10
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=theta,
        physical_parameters=np.asarray(physical_parameters, dtype=np.float64),
        parameter_names=tuple(
            parameter["name"] for parameter in prior_config["prior"]["parameters"]
        ),
        observations=np.asarray(observations, dtype=np.float32),
        condition_features=np.asarray(condition_features, dtype=np.float64),
        condition_feature_names=tuple(condition_feature_names),
        native_condition={"cell_id": 1, "rpt_cycle": 200},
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
            "condition_feature_names": list(condition_feature_names),
            "split": {
                "train_count": train_count,
                "validation_count": count - train_count,
                "ready_for_training": 0 < train_count < count,
            },
        },
    )


def _overridden(dataset: EndpointSbiDataset, **changes) -> EndpointSbiDataset:
    """Copy a validated dataset with selected attributes replaced (test-only)."""
    clone = object.__new__(EndpointSbiDataset)
    for name in (
        "candidate_ids",
        "sampling_coordinates",
        "physical_parameters",
        "parameter_names",
        "observations",
        "condition_features",
        "condition_feature_names",
        "native_condition",
        "measured_condition_qv",
        "train_ids",
        "validation_ids",
        "attempts",
        "diagnostics",
        "metadata",
    ):
        object.__setattr__(clone, name, changes.get(name, getattr(dataset, name)))
    return clone


def _base_flow_spec() -> dict:
    config = __import__("json").loads(
        (ROOT / "configs/sbi_0p1c_posterior.json").read_text()
    )
    return config["flow"]


def test_training_inputs_are_224d_qv_then_condition(prior_config):
    dataset = _dataset(prior_config)
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)

    assert tuple(inputs["condition_feature_names"]) == CONDITION_FEATURE_NAMES
    assert inputs["x_train"].shape == (3, ENDPOINT_OBSERVATION_DIM)
    assert inputs["x_train"].dtype == np.float32
    assert inputs["x_train"].flags["C_CONTIGUOUS"]
    assert inputs["x_validation"].shape == (1, ENDPOINT_OBSERVATION_DIM)
    assert inputs["x_validation"].dtype == np.float32
    assert inputs["theta_train"].shape == (3, 11)
    assert inputs["theta_train"].dtype == np.float32
    assert inputs["theta_validation"].shape == (1, 11)
    np.testing.assert_array_equal(inputs["train_ids"], dataset.train_ids)
    np.testing.assert_array_equal(inputs["validation_ids"], dataset.validation_ids)

    train_rows = dataset.train_rows()
    validation_rows = dataset.validation_rows()
    flat = dataset.flattened_observations()
    expected_train = np.concatenate(
        (
            flat[train_rows],
            dataset.condition_features[train_rows].astype(np.float32),
        ),
        axis=1,
    )
    expected_validation = np.concatenate(
        (
            flat[validation_rows],
            dataset.condition_features[validation_rows].astype(np.float32),
        ),
        axis=1,
    )
    np.testing.assert_array_equal(inputs["x_train"], expected_train)
    np.testing.assert_array_equal(inputs["x_validation"], expected_validation)
    np.testing.assert_array_equal(
        inputs["x_train"][:, :QV_OBSERVATION_DIM], flat[train_rows]
    )
    np.testing.assert_array_equal(
        inputs["x_train"][:, QV_OBSERVATION_DIM:],
        dataset.condition_features[train_rows].astype(np.float32),
    )
    np.testing.assert_array_equal(
        inputs["theta_train"], dataset.sampling_coordinates[train_rows].astype(np.float32)
    )

    measured = dataset.measured_condition_qv.reshape(-1)
    assert not np.array_equal(inputs["x_train"][0, :QV_OBSERVATION_DIM], measured)

    metadata = inputs["metadata"]
    assert metadata["dataset_status"] == ENDPOINT_SBI_DATASET_STATUS
    assert metadata["input_dim"] == ENDPOINT_OBSERVATION_DIM == 224
    assert metadata["observation_dim"] == QV_OBSERVATION_DIM == 200
    assert metadata["condition_dim"] == CONDITION_DIM == 24
    assert metadata["condition_feature_names"] == list(CONDITION_FEATURE_NAMES)
    assert metadata["condition_feature_nan_total"] == 0
    assert metadata["parameter_truth_available"] is False
    assert metadata["posterior_generated"] is False
    assert metadata["training_started"] is False
    assert metadata["measured_condition_qv_used_for_training"] is False


def test_rejects_the_old_200d_sbi_dataset_status(prior_config):
    legacy = object.__new__(EndpointSbiDataset)
    object.__setattr__(
        legacy,
        "metadata",
        MappingProxyType(
            {"status": SBI_0P1C_200D_DATASET_STATUS, "experiment": ENDPOINT_SBI_EXPERIMENT}
        ),
    )
    with pytest.raises(ValueError, match="SBI_0.1C"):
        build_endpoint_training_inputs(legacy, prior_config=prior_config)


def test_rejects_wrong_observation_dtype_and_condition_layout(prior_config):
    dataset = _dataset(prior_config)

    bad_dtype = _overridden(
        dataset, observations=dataset.observations.astype(np.float64)
    )
    with pytest.raises(ValueError, match="float32"):
        build_endpoint_training_inputs(bad_dtype, prior_config=prior_config)

    bad_order = _overridden(
        dataset, condition_feature_names=tuple(reversed(CONDITION_FEATURE_NAMES))
    )
    with pytest.raises(ValueError, match="condition_feature_names"):
        build_endpoint_training_inputs(bad_order, prior_config=prior_config)

    bad_width = _overridden(
        dataset, condition_features=dataset.condition_features[:, :-1]
    )
    with pytest.raises(ValueError, match="condition_features"):
        build_endpoint_training_inputs(bad_width, prior_config=prior_config)


def test_rejects_theta_outside_the_registered_physical_domain(prior_config):
    theta = _theta(4)
    theta[1, 10] = 0.9  # theta_p_init upper bound is 0.3755
    dataset = _dataset(
        prior_config, theta=theta, physical_parameters=np.zeros((4, 11))
    )
    with pytest.raises(ValueError, match="physical"):
        build_endpoint_training_inputs(dataset, prior_config=prior_config)


def test_rejects_an_empty_training_split(prior_config):
    dataset = _dataset(prior_config, count=1)
    with pytest.raises(ValueError, match="non-empty"):
        build_endpoint_training_inputs(dataset, prior_config=prior_config)


def test_partially_missing_condition_features_are_rejected_without_filling(prior_config):
    features = _condition_features(4)
    features[0, 5] = np.nan
    dataset = _dataset(prior_config, condition_features=features)

    with pytest.raises(ValueError, match="partially missing"):
        build_endpoint_training_inputs(dataset, prior_config=prior_config)


def test_all_nan_condition_column_is_dropped_not_filled(prior_config):
    features = _condition_features(4)
    features[:, 5] = np.nan
    dataset = _dataset(prior_config, condition_features=features)
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)

    dropped_name = CONDITION_FEATURE_NAMES[5]
    effective_names = tuple(
        name for name in CONDITION_FEATURE_NAMES if name != dropped_name
    )
    assert tuple(inputs["condition_feature_names"]) == effective_names
    assert inputs["dropped_condition_features"] == (dropped_name,)
    assert inputs["condition_dim"] == CONDITION_DIM - 1
    assert inputs["x_train"].shape == (3, QV_OBSERVATION_DIM + CONDITION_DIM - 1)
    expected_features = np.delete(
        dataset.condition_features[dataset.train_rows()], 5, axis=1
    )
    np.testing.assert_array_equal(
        inputs["x_train"][:, QV_OBSERVATION_DIM:],
        expected_features.astype(np.float32),
    )
    assert np.isfinite(inputs["x_train"]).all()

    metadata = inputs["metadata"]
    assert metadata["condition_dim"] == CONDITION_DIM - 1
    assert metadata["input_dim"] == QV_OBSERVATION_DIM + CONDITION_DIM - 1
    assert metadata["dropped_condition_features"] == [dropped_name]
    assert metadata["condition_feature_nan_total"] == 0


def test_constant_condition_column_is_dropped_not_scaled(prior_config):
    features = _condition_features(4)
    features[:, 6] = 7.0
    dataset = _dataset(prior_config, condition_features=features)
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)

    dropped_name = CONDITION_FEATURE_NAMES[6]
    assert inputs["dropped_condition_features"] == (dropped_name,)
    assert inputs["constant_condition_features"] == (dropped_name,)
    assert inputs["condition_dim"] == CONDITION_DIM - 1
    assert inputs["x_train"].shape == (3, QV_OBSERVATION_DIM + CONDITION_DIM - 1)
    assert inputs["metadata"]["constant_condition_features"] == [dropped_name]


def test_all_constant_condition_features_leave_the_200d_qv_input(prior_config):
    features = np.zeros((4, CONDITION_DIM), dtype=np.float64)
    dataset = _dataset(prior_config, condition_features=features)
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)

    assert inputs["condition_dim"] == 0
    assert inputs["condition_feature_names"] == ()
    assert set(inputs["dropped_condition_features"]) == set(CONDITION_FEATURE_NAMES)
    assert inputs["x_train"].shape == (3, QV_OBSERVATION_DIM)
    np.testing.assert_array_equal(
        inputs["x_train"],
        dataset.observations[dataset.train_rows()].reshape(3, QV_OBSERVATION_DIM),
    )
    assert inputs["metadata"]["input_dim"] == QV_OBSERVATION_DIM
    assert "dropped" in inputs["metadata"]["input_assembly"]


def test_network_spec_adapts_to_224_without_mutating_the_base():
    base = _base_flow_spec()
    original = copy.deepcopy(base)

    spec = build_endpoint_network_spec(base)

    assert spec["embedding"]["input_dim"] == ENDPOINT_OBSERVATION_DIM
    assert spec["observation_dim"] == ENDPOINT_OBSERVATION_DIM
    assert spec["condition_dim"] == CONDITION_DIM
    assert base == original
    assert base["embedding"]["input_dim"] == QV_OBSERVATION_DIM
    assert spec["embedding"]["output_dim"] == base["embedding"]["output_dim"]


def test_network_spec_preserves_registered_recipe_fields():
    base = {
        "model": "nsf",
        "z_score_theta": "independent",
        "z_score_x": "none",
        "hidden_features": 16,
        "num_transforms": 2,
        "num_bins": 4,
        "embedding": {
            "kind": "fc",
            "input_dim": 200,
            "output_dim": 8,
            "num_layers": 2,
            "num_hiddens": 16,
        },
        "parameter_count": 11,
        "observation_dim": 200,
        "sampling_bounds": [[0.0, 1.0]] * 11,
    }
    spec = build_endpoint_network_spec(base)

    for key in (
        "model",
        "z_score_theta",
        "z_score_x",
        "hidden_features",
        "num_transforms",
        "num_bins",
        "parameter_count",
        "sampling_bounds",
    ):
        assert spec[key] == base[key]
    assert spec["observation_dim"] == 224


@pytest.mark.parametrize("condition_dim", [-1, 25])
def test_network_spec_rejects_invalid_or_unnamed_condition_axis(condition_dim):
    with pytest.raises(ValueError, match="condition"):
        build_endpoint_network_spec(_base_flow_spec(), condition_dim=condition_dim)


def test_network_spec_accepts_a_dropped_condition_column():
    spec = build_endpoint_network_spec(_base_flow_spec(), condition_dim=CONDITION_DIM - 1)

    assert spec["condition_dim"] == CONDITION_DIM - 1
    assert spec["observation_dim"] == QV_OBSERVATION_DIM + CONDITION_DIM - 1
    assert spec["embedding"]["input_dim"] == QV_OBSERVATION_DIM + CONDITION_DIM - 1
    assert f"{CONDITION_DIM - 1}D" in spec["input_assembly"]


def test_network_spec_accepts_zero_condition_dim():
    spec = build_endpoint_network_spec(_base_flow_spec(), condition_dim=0)

    assert spec["condition_dim"] == 0
    assert spec["observation_dim"] == QV_OBSERVATION_DIM
    assert spec["embedding"]["input_dim"] == QV_OBSERVATION_DIM
    assert "dropped" in spec["input_assembly"]


def test_network_spec_rejects_wrong_embedding_or_base_width():
    base = _base_flow_spec()
    with pytest.raises(ValueError, match="embedding"):
        build_endpoint_network_spec(
            dict(base, embedding=dict(base["embedding"], kind="cnn"))
        )
    with pytest.raises(ValueError, match="200"):
        build_endpoint_network_spec(
            dict(base, embedding=dict(base["embedding"], input_dim=100))
        )
    with pytest.raises(TypeError):
        build_endpoint_network_spec(None)


def test_network_builder_rejects_an_embedding_width_mismatch():
    spec = build_endpoint_network_spec(_base_flow_spec())
    bad = dict(spec, embedding=dict(spec["embedding"], input_dim=QV_OBSERVATION_DIM))
    with pytest.raises(ValueError, match="input_dim"):
        build_endpoint_network_builder(bad)


def test_network_builder_accepts_388d_full_native_feature_axis():
    import torch

    base = _base_flow_spec()
    base.update({"hidden_features": 8, "num_transforms": 2, "num_bins": 4})
    base["embedding"].update({"output_dim": 8, "num_hiddens": 8})
    names = tuple(f"native_differential_state.state[{index}]" for index in range(188))
    units = tuple("1" for _ in names)
    blocks = ({"name": "native_differential_state", "start": 0, "stop": 188},)
    spec = build_endpoint_network_spec(
        base,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema="full_native_endpoint_v1",
    )
    theta = torch.zeros((2, 11), dtype=torch.float32)
    x = torch.zeros((2, 388), dtype=torch.float32)

    estimator = build_endpoint_network_builder(spec)(theta, x)

    assert spec["observation_dim"] == 388
    assert spec["condition_dim"] == 188
    assert tuple(estimator.log_prob(theta, x).shape) == (1, 2)


def test_network_spec_and_builder_accept_named_full_native_188d_condition():
    import torch

    names = tuple(f"native_differential_state.state[{index}]" for index in range(188))
    units = tuple("1" for _ in names)
    blocks = ({"name": "native_differential_state", "start": 0, "stop": 188},)
    base = _base_flow_spec()
    spec = build_endpoint_network_spec(
        base,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema="full_native_endpoint_v1",
    )

    assert spec["observation_dim"] == QV_OBSERVATION_DIM + 188 == 388
    assert spec["embedding"]["input_dim"] == 388
    assert spec["condition_feature_names"] == list(names)
    assert spec["condition_schema"] == "full_native_endpoint_v1"
    builder = build_endpoint_network_builder(spec)
    theta = torch.zeros((2, 11), dtype=torch.float32)
    x = torch.zeros((2, 388), dtype=torch.float32)
    estimator = builder(theta, x)
    assert tuple(estimator.log_prob(theta, x).shape) == (1, 2)


def test_network_builder_accepts_the_224d_flattened_input(prior_config):
    _assert_builder_accepts(prior_config, drop_condition_column=False)


def test_network_builder_accepts_a_dropped_condition_width(prior_config):
    _assert_builder_accepts(prior_config, drop_condition_column=True)


def test_network_builder_accepts_the_200d_input(prior_config):
    _assert_builder_accepts(prior_config, drop_all_condition_columns=True)


def _assert_builder_accepts(
    prior_config,
    *,
    drop_condition_column: bool = False,
    drop_all_condition_columns: bool = False,
):
    import torch

    base = _base_flow_spec()
    tiny = dict(
        base,
        hidden_features=16,
        num_transforms=2,
        num_bins=4,
        embedding=dict(base["embedding"], output_dim=8, num_hiddens=16),
    )
    if drop_all_condition_columns:
        condition_dim = 0
    elif drop_condition_column:
        condition_dim = CONDITION_DIM - 1
    else:
        condition_dim = CONDITION_DIM
    spec = build_endpoint_network_spec(tiny, condition_dim=condition_dim)
    builder = build_endpoint_network_builder(spec)

    dataset = _dataset(prior_config)
    if drop_condition_column:
        features = dataset.condition_features.copy()
        features[:, 5] = np.nan
        dataset = _dataset(prior_config, condition_features=features)
    elif drop_all_condition_columns:
        dataset = _dataset(
            prior_config,
            condition_features=np.zeros((4, CONDITION_DIM), dtype=np.float64),
        )
    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)
    theta = torch.as_tensor(inputs["theta_train"], dtype=torch.float32)
    x = torch.as_tensor(inputs["x_train"], dtype=torch.float32)
    assert x.shape == (3, QV_OBSERVATION_DIM + condition_dim)

    estimator = builder(theta, x)
    log_prob = estimator.log_prob(theta, x)

    assert log_prob.shape == (1, theta.shape[0])
    assert torch.isfinite(log_prob).all()


