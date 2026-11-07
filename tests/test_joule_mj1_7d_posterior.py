"""Component tests for the gated 7D posterior adapter and safe artifact roundtrip."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from calibration import joule_mj1_7d_training as training_module
from calibration import joule_mj1_7d_posterior as posterior_module
from calibration.joule_mj1_7d_posterior import (
    JouleMj1SevenDPosterior,
    load_seven_d_posterior,
    save_seven_d_posterior,
)


RAW_OBSERVATION = np.linspace(-0.25, 0.25, 488, dtype=np.float64)
BASE_CHOLESKY = np.eye(488, dtype=np.float64)


class _FakeEstimator(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, device=device))


class _FakePosterior:
    def __init__(self, *, scenario=None, device="cpu"):
        self.scenario = scenario
        self.posterior_estimator = _FakeEstimator(device=device)
        self.sample_calls = []
        self.log_prob_calls = []
        self.sample_result = torch.tensor(
            [[-18.0, -4.2, -7.0, -10.0, -17.0, -8.5, -24.0]],
            dtype=torch.float32,
        ).repeat(2, 1)

    def sample(self, sample_shape=torch.Size(), *, x=None):
        self.sample_calls.append((sample_shape, x))
        return self.sample_result

    def log_prob(self, theta, *, x=None):
        self.log_prob_calls.append((theta, x))
        if x.shape[0] != 1:
            raise ValueError("DirectPosterior requires a single observation row")
        return torch.full((theta.shape[0],), -1.25, dtype=theta.dtype, device=theta.device)


def _test_execution_config(**overrides):
    config = {
        "posterior_execution_authorized": True,
        "posterior_execution_authorization": "test-only-fake-posterior-contract",
    }
    config.update(overrides)
    return config


def _adapter(posterior=None, *, scenario="base", config=None, factor=None):
    return JouleMj1SevenDPosterior(
        _FakePosterior(scenario=scenario) if posterior is None else posterior,
        scenario=scenario,
        base_cholesky=BASE_CHOLESKY if factor is None else factor,
        config=config,
    )


def test_default_contract_blocks_sample_and_log_prob_before_posterior_calls():
    posterior = _FakePosterior()
    adapter = _adapter(posterior)

    assert adapter.posterior_execution_authorized is False
    assert adapter.posterior_execution_authorization is None
    assert adapter.scenario == "base"
    assert adapter.parameter_coordinates == "log10"
    assert posterior.sample_calls == []
    assert posterior.log_prob_calls == []

    invalid_observation = np.full(488, np.nan, dtype=np.float64)
    with pytest.raises(PermissionError, match="posterior execution"):
        adapter.sample(torch.Size([2]), raw_observation=invalid_observation)
    with pytest.raises(PermissionError, match="posterior execution"):
        adapter.log_prob(torch.zeros(7), raw_observation=invalid_observation)

    assert posterior.sample_calls == []
    assert posterior.log_prob_calls == []


@pytest.mark.parametrize("scenario", ["low", "base", "high"])
def test_sample_forwards_one_whitened_condition_and_preserves_sbi_single_x_shape(
    scenario, monkeypatch
):
    posterior = _FakePosterior(scenario=scenario)
    factor = np.eye(488, dtype=np.float64)
    raw = RAW_OBSERVATION.copy()
    raw_before = raw.copy()
    received = {}

    def whiten(values, *, base_cholesky=None):
        received["factor"] = base_cholesky
        received["input_shape"] = np.asarray(values).shape
        return np.asarray(values, dtype=np.float32)

    monkeypatch.setattr(
        training_module, "whiten_difference_observation", whiten, raising=False
    )
    adapter = _adapter(
        posterior,
        scenario=scenario,
        config=_test_execution_config(),
        factor=factor,
    )
    sample_shape = torch.Size([2])
    result = adapter.sample(sample_shape, raw_observation=raw)

    assert received["factor"] is factor
    assert received["input_shape"] == (488,)
    assert np.array_equal(raw, raw_before)
    assert result is posterior.sample_result
    assert result.shape == (2, 7)
    assert torch.equal(result[..., 0], torch.full((2,), -18.0))
    assert len(posterior.sample_calls) == 1
    seen_shape, condition = posterior.sample_calls[0]
    assert seen_shape == sample_shape
    assert condition.shape == (1, 488)
    assert condition.dtype == torch.float32
    assert condition.device.type == "cpu"
    torch.testing.assert_close(condition[0], torch.as_tensor(raw_before, dtype=torch.float32))
    assert adapter.scenario == scenario


def test_log_prob_retains_theta_batch_and_forwards_single_condition(monkeypatch):
    posterior = _FakePosterior()
    raw = RAW_OBSERVATION.copy()
    received = {}

    def whiten(values, *, base_cholesky=None):
        received["factor"] = base_cholesky
        return np.asarray(values, dtype=np.float32)

    monkeypatch.setattr(
        training_module, "whiten_difference_observation", whiten, raising=False
    )
    adapter = _adapter(posterior, config=_test_execution_config())
    theta = torch.arange(21, dtype=torch.float64).reshape(3, 7)
    theta_before = theta.clone()
    result = adapter.log_prob(theta, raw_observation=raw)

    assert torch.equal(theta, theta_before)
    assert result.shape == (3,)
    assert torch.equal(result, torch.full((3,), -1.25))
    assert received["factor"] is BASE_CHOLESKY
    assert len(posterior.log_prob_calls) == 1
    forwarded_theta, condition = posterior.log_prob_calls[0]
    assert forwarded_theta.shape == (3, 7)
    assert forwarded_theta.dtype == torch.float32
    assert forwarded_theta.device.type == "cpu"
    assert condition.shape == (1, 488)
    assert condition.dtype == torch.float32


def test_single_log_prob_vector_keeps_a_leading_pair_dimension(monkeypatch):
    posterior = _FakePosterior()
    monkeypatch.setattr(
        training_module,
        "whiten_difference_observation",
        lambda values, *, base_cholesky=None: np.asarray(values, dtype=np.float32),
        raising=False,
    )
    adapter = _adapter(posterior, config=_test_execution_config())

    result = adapter.log_prob(torch.zeros(7), raw_observation=RAW_OBSERVATION)

    assert result.shape == (1,)
    forwarded_theta, condition = posterior.log_prob_calls[0]
    assert forwarded_theta.shape == (1, 7)
    assert condition.shape == (1, 488)


@pytest.mark.parametrize("scenario", ["", "median", "LOW"])
def test_unknown_scenario_is_rejected(scenario):
    with pytest.raises(ValueError, match="scenario"):
        _adapter(scenario=scenario)


def test_authorized_execution_requires_a_nonempty_named_authorization():
    posterior = _FakePosterior()
    with pytest.raises(ValueError, match="authorization"):
        _adapter(
            posterior,
            config={
                "posterior_execution_authorized": True,
                "posterior_execution_authorization": None,
            },
        )


def test_scenario_metadata_must_match_the_fixed_inference_object():
    with pytest.raises(ValueError, match="scenario"):
        _adapter(_FakePosterior(scenario="high"), scenario="low")


def test_condition_and_scenario_cannot_be_overridden_per_call():
    posterior = _FakePosterior()
    adapter = _adapter(posterior, config=_test_execution_config())

    with pytest.raises(ValueError, match="fixed by this wrapper"):
        adapter.sample(
            torch.Size([2]),
            raw_observation=RAW_OBSERVATION,
            x=torch.zeros((1, 488)),
        )
    with pytest.raises(ValueError, match="fixed by this wrapper"):
        adapter.log_prob(
            torch.zeros(7),
            raw_observation=RAW_OBSERVATION,
            scenario="high",
        )

    assert posterior.sample_calls == []
    assert posterior.log_prob_calls == []


def test_sample_rejects_a_posterior_with_the_wrong_event_dimension():
    posterior = _FakePosterior()
    posterior.sample_result = torch.zeros((2, 1, 11))
    adapter = _adapter(posterior, config=_test_execution_config())

    with pytest.raises(ValueError, match="seven-dimensional"):
        adapter.sample(torch.Size([2]), raw_observation=RAW_OBSERVATION)


def test_log_prob_rejects_a_result_that_drops_the_pair_batch_dimension():
    class _ScalarLogProbPosterior(_FakePosterior):
        def log_prob(self, theta, *, x=None):
            self.log_prob_calls.append((theta, x))
            return torch.tensor(-1.25)

    posterior = _ScalarLogProbPosterior()
    adapter = _adapter(posterior, config=_test_execution_config())

    with pytest.raises(ValueError, match="one value per parameter row"):
        adapter.log_prob(torch.zeros(7), raw_observation=RAW_OBSERVATION)


def test_real_base_whitening_is_connected_through_wrapper_to_fake_posterior():
    error_model = training_module.build_working_error_model("base")
    factor = error_model.cholesky
    whitened = np.linspace(-1.0, 1.0, 488, dtype=np.float64)
    raw = factor @ whitened
    raw_before = raw.copy()
    posterior = _FakePosterior(scenario="base")
    adapter = _adapter(
        posterior,
        scenario="base",
        config=_test_execution_config(),
        factor=factor,
    )

    adapter.sample(torch.Size([2]), raw_observation=raw)

    assert adapter.base_cholesky is factor
    assert np.array_equal(raw, raw_before)
    assert len(posterior.sample_calls) == 1
    _, condition = posterior.sample_calls[0]
    assert condition.shape == (1, 488)
    assert condition.dtype == torch.float32
    torch.testing.assert_close(
        condition[0],
        torch.as_tensor(whitened, dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_training_artifact_gate_requires_named_unconsumed_training_and_trainer_metadata():
    config = json.loads(
        (Path(__file__).resolve().parents[1] / "configs/joule_mj1_7d_posterior.json").read_text()
    )
    valid_metadata = {
        "training_authorization": "training-ticket",
        "method_authorization": "approved-method",
        "epochs": 2,
        "optimizer_steps": 4,
    }

    with pytest.raises(PermissionError, match="approved training_execution"):
        posterior_module._validate_training_authorization(config, valid_metadata)

    config["training_execution"] = {
        "approved": True,
        "authorization": "training-ticket",
        "budget_consumed": False,
    }
    assert posterior_module._validate_training_authorization(config, valid_metadata) == "training-ticket"

    config["training_execution"]["budget_consumed"] = True
    with pytest.raises(PermissionError, match="unconsumed"):
        posterior_module._validate_training_authorization(config, valid_metadata)

    config["training_execution"]["budget_consumed"] = False
    with pytest.raises(ValueError, match="matching training authorization"):
        posterior_module._validate_training_authorization(
            config, {**valid_metadata, "training_authorization": "other-ticket"}
        )
    with pytest.raises(ValueError, match="positive optimizer_steps"):
        posterior_module._validate_training_authorization(
            config, {**valid_metadata, "optimizer_steps": 0}
        )


def test_actual_registered_nsf_weights_roundtrip_on_cpu_without_training_or_sampling(
    tmp_path, monkeypatch
):
    """Synthetic component fixture: real builder/state buffers, zero optimizer steps."""
    pytest.importorskip("sbi")
    config_path = Path(__file__).resolve().parents[1] / "configs/joule_mj1_7d_posterior.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    # Training approval is present only to prove that it does not open inference.
    config["training_execution"] = {
        "approved": True,
        "authorization": "test-fixture-only",
        "budget_consumed": False,
    }
    config["posterior_execution_authorized"] = False
    config["posterior_execution_authorization"] = None

    working_error = training_module.build_working_error_model("base", config=config)
    monkeypatch.setattr(
        training_module,
        "build_working_error_model",
        lambda scenario="base", *, config=None: working_error,
    )
    # Stub only the publication gate: this fixture intentionally has no optimizer updates.
    monkeypatch.setattr(
        posterior_module,
        "_validate_training_authorization",
        lambda payload, trainer_metadata: "test-fixture-only",
    )

    theta = np.linspace(-1.0, 1.0, 20 * 7, dtype=np.float32).reshape(20, 7)
    x = np.sin(np.arange(20 * 488, dtype=np.float32).reshape(20, 488) / 137.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(193)
        estimator = training_module.build_network_builder(config)(
            torch.from_numpy(theta), torch.from_numpy(x)
        )
    estimator.eval()
    probe_theta = torch.from_numpy(theta[:3].copy())
    probe_x = torch.from_numpy(x[:3].copy())
    with torch.no_grad():
        expected = estimator.log_prob(probe_theta, probe_x)

    output = tmp_path / "posterior_base"
    save_seven_d_posterior(
        output,
        estimator=estimator,
        scenario="base",
        base_cholesky=working_error.cholesky,
        construction_theta=theta,
        construction_x=x,
        dataset_manifest={"fixture_only": True},
        trainer_metadata={
            "training_authorization": "test-fixture-only",
            "method_authorization": "component-only",
            "epochs": 0,
            "optimizer_steps": 0,
            "train_candidate_ids": [],
            "validation_candidate_ids": [],
        },
        config=config,
    )

    assert (output / "estimator_state.pt").is_file()
    assert not (output / "posterior.pkl").exists()
    assert np.load(output / "construction_theta.npy", allow_pickle=False).shape == (2, 7)
    assert np.load(output / "construction_x.npy", allow_pickle=False).shape == (2, 488)
    loaded = load_seven_d_posterior(output, config=config, device="cpu")
    assert loaded.scenario == "base"
    assert loaded.posterior_execution_authorized is False
    assert loaded.posterior_execution_authorization is None
    actual_estimator = loaded._posterior.posterior_estimator
    assert actual_estimator.training is False
    with torch.no_grad():
        actual = actual_estimator.log_prob(probe_theta, probe_x)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert posterior_module._execution_policy(None) == (False, None)

    mismatched_identity = deepcopy(config)
    mismatched_identity["conditioning"]["draw_index"] += 1
    with pytest.raises(ValueError, match="registered inference identity"):
        load_seven_d_posterior(output, config=mismatched_identity, device="cpu")

    state_path = output / "estimator_state.pt"
    state_bytes = state_path.read_bytes()
    state_path.write_bytes(state_bytes + b"\x00")
    with pytest.raises(ValueError, match="file is missing or changed: estimator_state.pt"):
        load_seven_d_posterior(output, config=config, device="cpu")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        save_seven_d_posterior(
            output,
            estimator=estimator,
            scenario="base",
            base_cholesky=working_error.cholesky,
            construction_theta=theta,
            construction_x=x,
            dataset_manifest={"fixture_only": True},
            trainer_metadata={"fixture_only": True},
            config=config,
        )


def test_capacity_scheduled_reduced_nsf_loads_against_saved_full_recipe(tmp_path, monkeypatch):
    """Job 40645 saved 32/3/32 weights while metadata kept the registered 128/5 recipe."""
    pytest.importorskip("sbi")
    from calibration.joule_mj1_7d_training_release import scheduled_network_recipe

    config_path = Path(__file__).resolve().parents[1] / "configs/joule_mj1_7d_posterior.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train_ids = list(range(32))
    config["training_execution"] = {
        "approved": True,
        "authorization": "test-fixture-only",
        "budget_consumed": False,
    }
    config["posterior_execution_authorized"] = False
    config["posterior_execution_authorization"] = None
    config["training_hyperparameters"]["use_capacity_schedule"] = True
    config["dataset_policy"]["train_candidate_ids"] = train_ids

    working_error = training_module.build_working_error_model("base", config=config)
    monkeypatch.setattr(
        training_module,
        "build_working_error_model",
        lambda scenario="base", *, config=None: working_error,
    )
    monkeypatch.setattr(
        posterior_module,
        "_validate_training_authorization",
        lambda payload, trainer_metadata: "test-fixture-only",
    )

    theta = np.linspace(-1.0, 1.0, 8 * 7, dtype=np.float32).reshape(8, 7)
    x = np.sin(np.arange(8 * 488, dtype=np.float32).reshape(8, 488) / 137.0)
    recipe = scheduled_network_recipe(config["network_recipe"], len(train_ids))
    assert recipe["hidden_features"] == 32
    assert recipe["num_transforms"] == 3
    assert recipe["embedding"]["num_hiddens"] == 32
    assert config["network_recipe"]["hidden_features"] == 128
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(40645)
        estimator = training_module._builder_from_recipe(recipe)(
            torch.from_numpy(theta), torch.from_numpy(x)
        )
    estimator.eval()
    probe_theta = torch.from_numpy(theta[:3].copy())
    probe_x = torch.from_numpy(x[:3].copy())
    with torch.no_grad():
        expected = estimator.log_prob(probe_theta, probe_x)

    output = tmp_path / "posterior_base"
    save_seven_d_posterior(
        output,
        estimator=estimator,
        scenario="base",
        base_cholesky=working_error.cholesky,
        construction_theta=theta,
        construction_x=x,
        dataset_manifest={"fixture_only": True},
        trainer_metadata={
            "training_authorization": "test-fixture-only",
            "method_authorization": "component-only",
            "epochs": 0,
            "optimizer_steps": 0,
            "train_candidate_ids": train_ids,
            "validation_candidate_ids": [],
        },
        config=config,
    )
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    saved_config = json.loads((output / "training_config.json").read_text(encoding="utf-8"))
    assert metadata["network_recipe"]["hidden_features"] == 128
    assert metadata["network_recipe"]["num_transforms"] == 5
    assert metadata["network_recipe"]["embedding"]["num_hiddens"] == 128
    assert metadata["effective_network_recipe"]["hidden_features"] == 32
    assert metadata["effective_network_recipe"]["num_transforms"] == 3
    assert metadata["effective_network_recipe"]["embedding"]["num_hiddens"] == 32
    assert saved_config["training_hyperparameters"]["use_capacity_schedule"] is True
    assert saved_config["dataset_policy"]["train_candidate_ids"] == train_ids
    assert saved_config["network_recipe"]["hidden_features"] == 128

    loaded = load_seven_d_posterior(output, config=config, device="cpu")
    actual_estimator = loaded._posterior.posterior_estimator
    actual_state = actual_estimator.state_dict()
    assert actual_estimator.training is False
    assert not any("_transforms.7." in name for name in actual_state)
    assert actual_state["net._transform._transforms.1.transform_net.initial_layer.weight"].shape[0] == 32
    for name, value in estimator.state_dict().items():
        assert actual_state[name].shape == value.shape
    with torch.no_grad():
        actual = actual_estimator.log_prob(probe_theta, probe_x)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert loaded.posterior_execution_authorized is False

    metadata["trainer_metadata"]["train_candidate_ids"] = list(range(128))
    (output / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="capacity-schedule"):
        load_seven_d_posterior(output, config=config, device="cpu")


def test_cholesky_comparison_accepts_one_ulp_but_not_a_material_difference():
    from calibration.joule_mj1_7d_posterior import _cholesky_matches

    factor = np.eye(4, dtype=np.float64)
    one_ulp = factor.copy()
    one_ulp[0, 0] = np.nextafter(1.0, 2.0)
    material = factor.copy()
    material[0, 0] = 1.0 + 1e-6
    assert _cholesky_matches(one_ulp, factor) is True
    assert _cholesky_matches(material, factor) is False
