"""Component tests for working-error and network-coordinate interfaces only."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from calibration import joule_mj1_7d_training as training
from calibration.joule_mj1_7d_training import build_working_error_model


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/joule_mj1_7d_posterior.json"
EXPECTED_BLOCKS = (
    ("m_capacity", 399, "Ah"),
    ("rpt_capacity", 4, "Ah"),
    ("pulse_r_0p5c", 51, "ohm"),
    ("pulse_r_0p1c", 34, "ohm"),
)


def _block_config(name):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    return next(block for block in config["working_error"]["blocks"] if block["name"] == name)


def test_builder_constructs_frozen_488d_block_diagonal_covariance_and_factor():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    before = deepcopy(config)
    model = build_working_error_model("base", config=config)

    assert model.scenario == "base"
    assert model.amplitude_multiplier == 1.0
    assert model.dimension == 488
    assert model.covariance.shape == model.cholesky.shape == (488, 488)
    assert model.covariance.dtype == model.cholesky.dtype == np.float64
    assert np.isfinite(model.covariance).all()
    assert np.isfinite(model.cholesky).all()
    np.testing.assert_allclose(model.covariance, model.covariance.T, rtol=0, atol=1e-15)
    np.testing.assert_allclose(model.cholesky @ model.cholesky.T, model.covariance, rtol=1e-12, atol=1e-15)
    assert np.all(np.diag(model.cholesky) > 0)
    assert tuple(model.block_slices) == tuple(name for name, _, _ in EXPECTED_BLOCKS)
    assert [model.block_slices[name].stop - model.block_slices[name].start for name, _, _ in EXPECTED_BLOCKS] == [399, 4, 51, 34]
    assert config == before

    slices = [model.block_slices[name] for name, _, _ in EXPECTED_BLOCKS]
    for i, left in enumerate(slices):
        for j, right in enumerate(slices):
            if i != j:
                assert np.count_nonzero(model.covariance[left, right]) == 0

    with pytest.raises(ValueError):
        model.covariance[0, 0] = 0.0
    with pytest.raises(TypeError):
        model.block_slices["new_block"] = slice(0, 1)


def test_reference_difference_covariance_uses_the_shared_baseline_term():
    model = build_working_error_model("base")
    m = model.block_slices["m_capacity"]
    rpt = model.block_slices["rpt_capacity"]
    r05 = model.block_slices["pulse_r_0p5c"]
    r01 = model.block_slices["pulse_r_0p1c"]

    # D K D.T gives 2*a^2*(1-rho) for a target-reference pair.
    m_cfg = _block_config("m_capacity")
    expected_m = 2 * m_cfg["base_amplitude"] ** 2 * (1 - np.exp(-1 / m_cfg["cycle_length"]))
    assert model.covariance[m.start, m.start] == pytest.approx(expected_m, rel=1e-13)

    rpt_cfg = _block_config("rpt_capacity")
    expected_rpt = 2 * rpt_cfg["base_amplitude"] ** 2 * (1 - np.exp(-100 / rpt_cfg["cycle_length"]))
    assert model.covariance[rpt.start, rpt.start] == pytest.approx(expected_rpt, rel=1e-13)

    # RPT200, SOC40 minus RPT100, SOC40; nominal SOC remains an explicit kernel axis.
    r_cfg = _block_config("pulse_r_0p5c")
    amp2 = r_cfg["base_amplitude"] ** 2
    rho_cycle = np.exp(-100 / r_cfg["cycle_length"])
    assert model.covariance[r05.start, r05.start] == pytest.approx(2 * amp2 * (1 - rho_cycle), rel=1e-13)
    # Adjacent SOC contrasts share both the target and reference SOC correlation.
    rho_soc = np.exp(-2.5 / r_cfg["soc_length_percentage_points"])
    expected_adjacent = 2 * amp2 * (rho_soc - rho_cycle * rho_soc)
    assert model.covariance[r05.start, r05.start + 1] == pytest.approx(expected_adjacent, rel=1e-13)

    r01_cfg = _block_config("pulse_r_0p1c")
    expected_r01 = 2 * r01_cfg["base_amplitude"] ** 2 * (
        1 - np.exp(-100 / r01_cfg["cycle_length"])
    )
    assert model.covariance[r01.start, r01.start] == pytest.approx(expected_r01, rel=1e-13)


def test_low_base_high_scenarios_scale_covariance_by_multiplier_squared():
    low = build_working_error_model("low")
    base = build_working_error_model("base")
    high = build_working_error_model("high")

    assert (low.amplitude_multiplier, base.amplitude_multiplier, high.amplitude_multiplier) == (0.5, 1.0, 2.0)
    np.testing.assert_allclose(low.covariance, 0.25 * base.covariance, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(high.covariance, 4.0 * base.covariance, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(low.cholesky, 0.5 * base.cholesky, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(high.cholesky, 2.0 * base.cholesky, rtol=1e-13, atol=1e-18)


def test_sample_requires_explicit_generator_reuses_factor_and_is_reproducible(monkeypatch):
    model = build_working_error_model("base")
    monkeypatch.setattr(np.linalg, "cholesky", lambda *_: pytest.fail("sample refactored covariance"))
    first = model.sample(np.random.default_rng(2345))
    second = model.sample(np.random.default_rng(2345))
    assert first.shape == (488,)
    assert first.dtype == np.float64
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    with pytest.raises(TypeError, match="Generator"):
        model.sample(None)
    with pytest.raises(ValueError, match="scenario"):
        build_working_error_model("best")


@pytest.mark.parametrize(
    ("field", "value"),
    (("jitter", 1e-10), ("select_best_scenario_by_real_residual", True)),
)
def test_builder_rejects_jitter_or_residual_based_scenario_selection(field, value):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["working_error"][field] = value
    with pytest.raises(ValueError, match="working_error"):
        build_working_error_model("base", config=config)


def test_cholesky_failure_is_propagated_without_jitter_or_fallback(monkeypatch):
    def fail(_):
        raise np.linalg.LinAlgError("registered factorization failure")

    monkeypatch.setattr(np.linalg, "cholesky", fail)
    with pytest.raises(np.linalg.LinAlgError, match="registered factorization failure"):
        build_working_error_model("base")


def test_metadata_identifies_working_discrepancy_not_calibrated_measurement_noise():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model = build_working_error_model("base", config=config)
    assert model.working_model_defined is True
    assert model.distribution == "gaussian"
    assert "not_calibrated_sensor_noise" in model.interpretation
    assert model.cross_block_independence_assumed is True
    assert model.jitter == 0.0
    assert np.all(model.mean == 0.0)
    assert model.measurement_error_calibrated is False
    assert model.uncertainty_propagated is False
    assert model.likelihood_defined is False
    assert model.parameter_truth_available is False
    assert model.verdict_emitted is False
    assert model.source_matched is False
    assert model.dataset_ready_for_training is False
    assert model.network_implemented is config["network_recipe"]["implemented"]
    assert model.trainer_implemented is config.get("trainer_method", {}).get("implemented", False)
    assert model.training_authorized is False
    assert model.posterior_execution_authorized is False


def test_math_builder_passes_through_posterior_authorization_metadata_without_gating():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["posterior_execution_authorized"] = True

    model = build_working_error_model("base", config=config)

    assert model.posterior_execution_authorized is True


def test_whiten_difference_observation_solves_with_reusable_base_factor_without_mutating_input():
    factor = np.eye(488, dtype=np.float64)
    factor[1, 0] = 0.25
    factor[7, 4] = -0.1
    vector = np.linspace(-2.0, 3.0, 488, dtype=np.float64)
    batch = np.stack((vector, vector * 0.5))
    original = batch.copy()

    whitened = training.whiten_difference_observation(batch, base_cholesky=factor)
    expected = np.linalg.solve(factor, batch.T).T

    assert whitened.shape == batch.shape
    assert whitened.dtype == np.float32
    np.testing.assert_allclose(whitened, expected.astype(np.float32), rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(batch, original)
    single = training.whiten_difference_observation(vector, base_cholesky=factor)
    assert single.shape == (488,)
    assert single.dtype == np.float32
    np.testing.assert_allclose(single, np.linalg.solve(factor, vector).astype(np.float32), rtol=1e-6, atol=1e-7)


def test_whitening_builds_base_factor_by_default_and_reuses_explicit_factor(monkeypatch):
    factor = np.diag(np.linspace(0.5, 1.5, 488))
    calls = []

    class Model:
        cholesky = factor

    def build(scenario):
        calls.append(scenario)
        return Model()

    monkeypatch.setattr(training, "build_working_error_model", build)
    values = np.ones(488, dtype=np.float64)
    default = training.whiten_difference_observation(values)
    assert calls == ["base"]
    np.testing.assert_allclose(default, (values / np.diag(factor)).astype(np.float32))

    calls.clear()
    first = training.whiten_difference_observation(values, base_cholesky=factor)
    second = training.whiten_difference_observation(values * 2, base_cholesky=factor)
    assert calls == []
    np.testing.assert_allclose(second, 2 * first)


@pytest.mark.parametrize(
    "values",
    [
        np.full(488, np.nan),
        np.full(488, np.inf),
        np.ma.array(np.ones(488), mask=np.arange(488) == 12),
        np.ones((2, 487)),
        np.ones((1, 1, 488)),
    ],
)
def test_whitening_rejects_missing_nonfinite_or_wrong_axis(values):
    with pytest.raises(ValueError):
        training.whiten_difference_observation(values, base_cholesky=np.eye(488))


def test_network_builder_adapts_registered_recipe_to_shared_sbi_builder(monkeypatch):
    received = {}
    sentinel_result = object()

    def fake_generic_builder(spec):
        received.update(spec)
        return lambda theta, x: sentinel_result

    fake_module = ModuleType("calibration.sbi_0p1c_posterior")
    fake_module.build_network_builder = fake_generic_builder
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", fake_module)
    builder = training.build_network_builder()

    assert callable(builder)
    assert builder(np.zeros((3, 7)), np.zeros((3, 488))) is sentinel_result
    assert received == {
        "model": "nsf",
        "z_score_theta": "independent",
        "z_score_x": "none",
        "hidden_features": 128,
        "num_transforms": 5,
        "num_bins": 10,
        "embedding": {
            "kind": "fc",
            "input_dim": 488,
            "output_dim": 64,
            "num_layers": 2,
            "num_hiddens": 128,
        },
    }

    with pytest.raises(ValueError, match="theta input"):
        builder(np.zeros((3, 11)), np.zeros((3, 488)))
    with pytest.raises(ValueError, match="x input"):
        builder(np.zeros((3, 7)), np.zeros((3, 506)))
    with pytest.raises(ValueError, match="same batch size"):
        builder(np.zeros((3, 7)), np.zeros((2, 488)))


def test_trained_network_builder_uses_capacity_schedule_widths(monkeypatch):
    received = []

    def fake_generic_builder(spec):
        received.append(dict(spec))
        return lambda theta, x: object()

    fake_module = ModuleType("calibration.sbi_0p1c_posterior")
    fake_module.build_network_builder = fake_generic_builder
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", fake_module)
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["training_hyperparameters"] = dict(config["training_hyperparameters"])
    config["training_hyperparameters"]["use_capacity_schedule"] = True
    config["dataset_policy"] = dict(config["dataset_policy"])

    for count, hidden, transforms, embedding_hiddens in (
        (32, 32, 3, 32),
        (64, 32, 3, 32),
        (127, 32, 3, 32),
        (128, 128, 5, 128),
    ):
        config["dataset_policy"]["train_candidate_ids"] = list(range(count))
        training.build_trained_network_builder(config)
        spec = received[-1]
        assert spec["hidden_features"] == hidden
        assert spec["num_transforms"] == transforms
        assert spec["embedding"]["num_hiddens"] == embedding_hiddens
        assert config["network_recipe"]["hidden_features"] == 128
        assert config["network_recipe"]["num_transforms"] == 5

    training.build_network_builder(config)
    assert received[-1]["hidden_features"] == 128
    assert received[-1]["num_transforms"] == 5
    assert received[-1]["embedding"]["num_hiddens"] == 128

    config["dataset_policy"]["train_candidate_ids"] = list(range(32))
    with pytest.raises(ValueError, match="capacity-schedule"):
        training.build_trained_network_builder(
            config,
            trainer_metadata={"train_candidate_ids": list(range(128))},
        )
    config["dataset_policy"]["train_candidate_ids"] = None
    with pytest.raises(ValueError, match="distinct training-candidate count"):
        training.build_trained_network_builder(config)


def test_trained_network_builder_rejects_invalid_candidate_count_types():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["training_hyperparameters"] = dict(config["training_hyperparameters"])
    config["training_hyperparameters"]["use_capacity_schedule"] = True
    config["dataset_policy"] = dict(config["dataset_policy"])
    config["dataset_policy"]["train_candidate_ids"] = list(range(32))
    for bad in (True, 7.5, "32"):
        with pytest.raises(TypeError, match="n_train_candidates"):
            training.build_trained_network_builder(config, n_train_candidates=bad)


def test_network_builder_rejects_unapproved_recipe_before_generic_builder(monkeypatch):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["network_recipe"]["approved"] = False
    fake_module = ModuleType("calibration.sbi_0p1c_posterior")
    fake_module.build_network_builder = lambda *_: pytest.fail(
        "unapproved recipe reached the estimator builder"
    )
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", fake_module)
    with pytest.raises(ValueError, match="network recipe"):
        training.build_network_builder(config)


def _dataset_config():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["dataset_policy"] = {
        "approved": True,
        "authorization": "synthetic test approval",
        "candidate_ids": [5, 37],
        "train_candidate_ids": [37],
        "validation_candidate_ids": [5],
        "generator_fingerprint": "synthetic-generator-sha256",
        "admission_policy": "success_complete_resolved_ic",
    }
    return config


def _candidate_source(tmp_path, config):
    source = tmp_path / "synthetic-source"
    source.mkdir()
    lower, upper = training._prior_bounds()
    candidates = []
    for candidate_id, fraction, status in (
        (5, 0.25, "completed"),
        (37, 0.75, "completed"),
        (99, 0.50, "failed"),
    ):
        theta = lower + fraction * (upper - lower)
        observation_file = None
        observation_sha = None
        if status == "completed":
            observation_file = f"candidate_{candidate_id}.npz"
            observation_path = source / observation_file
            np.savez_compressed(
                observation_path,
                candidate_id=np.int64(candidate_id),
                theta_log10=theta.astype(np.float64),
                predicted_difference_488=np.full(488, candidate_id / 100.0, dtype=np.float64),
                source_available=np.ones(488, dtype=bool),
                prediction_available=np.ones(488, dtype=bool),
                paired_available=np.ones(488, dtype=bool),
            )
            observation_sha = training._sha256_file(observation_path)
            source_files = [{"path": observation_file, "sha256": observation_sha}]
        else:
            terminal_file = f"candidate_{candidate_id}_terminal.json"
            terminal_path = source / terminal_file
            terminal_path.write_text(json.dumps({"status": status, "reason": "synthetic fixture"}),
                                     encoding="utf-8")
            source_files = [{"path": terminal_file, "sha256": training._sha256_file(terminal_path)}]

        record = {
            "candidate_id": candidate_id,
            "sampling_role": "iid_prior_draw" if candidate_id != 99 else "diagnostic",
            "generator_fingerprint": config["dataset_policy"]["generator_fingerprint"],
            "prior_config_sha256": config["prior_config_sha256"],
            "observation_contract_sha256": config["observation_contract_sha256"],
            "conditioning": config["conditioning"],
            "candidate_identity": {
                "cell_id": config["conditioning"]["cell_id"],
                "rpt_cycle": config["conditioning"]["rpt_cycle"],
                "draw_index": config["conditioning"]["draw_index"],
                "seven_d_log10_values": theta.tolist(),
            },
            "source_identity": {"run_id": "synthetic-fixture", "source_files": source_files},
            "status": status,
            "ic_resolution_status": "resolved" if status == "completed" else "unresolved",
            "initial_state_audit_passed": status == "completed",
            "terminal_metadata": {"status": status, "fixture": True},
            "diagnostics": {"fixture": True, "ic": "resolved" if status == "completed" else "unresolved"},
        }
        if observation_file is not None:
            record["observation_file"] = observation_file
            record["observation_file_sha256"] = observation_sha
        candidates.append(record)

    source_manifest = {
        "purpose": "joule_mj1_7d_candidate_training_source",
        "generator_fingerprint": config["dataset_policy"]["generator_fingerprint"],
        "prior_config_sha256": config["prior_config_sha256"],
        "observation_contract_sha256": config["observation_contract_sha256"],
        "conditioning": config["conditioning"],
        "failure_selection_effect": {
            "attempted_candidate_ids": [5, 37, 99],
            "completed_candidate_ids": [5, 37],
            "failed_candidate_ids": [99],
            "selection_conditioned_on_success": True,
        },
        "candidates": candidates,
    }
    (source / "manifest.json").write_text(json.dumps(source_manifest), encoding="utf-8")
    return source, source_manifest


def test_candidate_dataset_freeze_keeps_arbitrary_ids_and_all_failure_metadata(tmp_path):
    config = _dataset_config()
    source, source_manifest = _candidate_source(tmp_path, config)
    destination = tmp_path / "frozen"

    manifest = training.freeze_candidate_dataset(source, destination, config=config)
    dataset = training.load_frozen_candidate_dataset(destination, config=config)

    assert manifest["candidate_ids"] == [5, 37]
    assert dataset["candidate_ids"].tolist() == [5, 37]
    assert dataset["train_candidate_ids"].tolist() == [37]
    assert dataset["validation_candidate_ids"].tolist() == [5]
    assert dataset["train_rows"].tolist() == [1]
    assert dataset["validation_rows"].tolist() == [0]
    assert dataset["candidate_records"]["source_manifest"] == source_manifest
    retained = dataset["candidate_records"]["candidates"]
    failed = next(item for item in retained if item["record"]["candidate_id"] == 99)
    assert failed["selected_for_training_dataset"] is False
    assert failed["record"]["diagnostics"]["ic"] == "unresolved"
    assert manifest["failure_selection_effect"]["selection_conditioned_on_success"] is True
    assert manifest["measured_observation_values_used"] is False
    assert manifest["synthetic_augmentation_applied"] is False
    assert (destination / "README.md").is_file()
    assert set(manifest["files_sha256"]) == set(training._FROZEN_FILES)

    with pytest.raises(FileExistsError, match="overwrite"):
        training.freeze_candidate_dataset(source, destination, config=config)


def test_candidate_dataset_freeze_requires_dataset_approval_before_source_reads(tmp_path):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    source = tmp_path / "does-not-exist"
    destination = tmp_path / "frozen"

    with pytest.raises(PermissionError, match="dataset_policy.approved"):
        training.freeze_candidate_dataset(source, destination, config=config)

    assert not destination.exists()


def test_candidate_dataset_freeze_does_not_auto_admit_diagnostic_or_unresolved_ic(tmp_path):
    config = _dataset_config()
    config["dataset_policy"].update({
        "candidate_ids": [5, 99],
        "train_candidate_ids": [5],
        "validation_candidate_ids": [99],
    })
    source, _ = _candidate_source(tmp_path, config)

    with pytest.raises(ValueError, match="not an admitted"):
        training.freeze_candidate_dataset(source, tmp_path / "frozen", config=config)

    assert not (tmp_path / "frozen").exists()


def test_candidate_dataset_freeze_rejects_changed_bound_source_file(tmp_path):
    config = _dataset_config()
    source, _ = _candidate_source(tmp_path, config)
    with (source / "candidate_37.npz").open("ab") as handle:
        handle.write(b"changed")

    with pytest.raises(ValueError, match="source file hash changed"):
        training.freeze_candidate_dataset(source, tmp_path / "frozen", config=config)


def test_training_gates_stop_before_frozen_data_or_torch_access(tmp_path, monkeypatch):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    monkeypatch.setattr(training, "load_frozen_candidate_dataset", lambda *_args, **_kwargs: pytest.fail(
        "unapproved execution read the frozen dataset"
    ))

    with pytest.raises(PermissionError, match="dataset_ready_for_training"):
        training.train_posterior(tmp_path / "missing", tmp_path / "output", config=config)

    assert not (tmp_path / "output").exists()


def test_synthetic_augmentation_uses_explicit_generator_and_shared_base_factor(monkeypatch):
    predicted = np.linspace(-1.0, 2.0, 488, dtype=np.float64)
    theta = np.linspace(-3.0, 1.0, 7, dtype=np.float64)
    dataset = {"theta_log10": theta[None, :], "predicted_difference_488": predicted[None, :]}
    factor = np.eye(488, dtype=np.float64)
    received_factors = []

    class ErrorModel:
        @staticmethod
        def sample(rng):
            return rng.standard_normal(488) * 0.01

    def identity_whitening(values, *, base_cholesky):
        received_factors.append(base_cholesky)
        return np.asarray(values, dtype=np.float32)

    monkeypatch.setattr(training, "whiten_difference_observation", identity_whitening)
    first = training._augment_split(dataset, np.asarray([0]), augmentation_count=2,
                                    rng=np.random.default_rng(91), working_error=ErrorModel(),
                                    base_cholesky=factor)
    second = training._augment_split(dataset, np.asarray([0]), augmentation_count=2,
                                     rng=np.random.default_rng(91), working_error=ErrorModel(),
                                     base_cholesky=factor)

    np.testing.assert_array_equal(first[0], np.repeat(theta[None, :], 2, axis=0).astype(np.float32))
    np.testing.assert_array_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    assert first[1].shape == (2, 488)
    assert not np.array_equal(first[1][0], predicted.astype(np.float32))
    assert len(received_factors) == 2 and all(item is factor for item in received_factors)


def test_train_epoch_driver_uses_npe_private_epoch_and_external_nll_without_real_optimizer(monkeypatch):
    torch_module = ModuleType("torch")
    torch_module.ones = lambda shape, device=None: np.ones(shape)
    contracts = ModuleType("sbi.inference.trainers._contracts")

    class LossArgsNPE:
        def __init__(self, *, proposal, calibration_kernel, force_first_round_loss):
            self.proposal = proposal
            self.calibration_kernel = calibration_kernel
            self.force_first_round_loss = force_first_round_loss

    contracts.LossArgsNPE = LossArgsNPE
    for name in ("sbi", "sbi.inference", "sbi.inference.trainers"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "sbi.inference.trainers._contracts", contracts)
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    class FakeNetwork:
        def __init__(self):
            self.mode = None

        def train(self):
            self.mode = "train"

        def eval(self):
            self.mode = "eval"

    class FakeInference:
        _device = "cpu"
        _prior = object()

        def __init__(self):
            self._round = -1
            self._neural_net = FakeNetwork()
            self.calls = []

        def _train_epoch(self, loader, clip_max_norm, loss_args):
            self.calls.append((loader, clip_max_norm, loss_args, self._round))
            return 10_000.0  # deliberately ignored in favor of row-count NLL below

    class FakeLoader:
        def __len__(self):
            return 2

    inference, loader = FakeInference(), FakeLoader()
    nll_calls = iter((2.0, 3.0, 2.5, 3.5, 3.0, 4.0))
    monkeypatch.setattr(training, "_conditional_nll", lambda *_args, **_kwargs: next(nll_calls))
    train = np.zeros((3, 7), dtype=np.float32)
    train_x = np.zeros((3, 488), dtype=np.float32)
    validation = np.ones((2, 7), dtype=np.float32)
    validation_x = np.ones((2, 488), dtype=np.float32)

    records = training._train_epochs(inference, loader, train, train_x, validation, validation_x,
                                     epochs=3, batch_size=2, clip_max_norm=1.0)

    assert len(inference.calls) == 3
    assert [call[3] for call in inference.calls] == [0, 0, 0]
    assert all(call[0] is loader and call[1] == 1.0 for call in inference.calls)
    assert all(call[2].force_first_round_loss is False for call in inference.calls)
    assert [item["train_nll"] for item in records] == [2.0, 2.5, 3.0]
    assert [item["external_validation_nll"] for item in records] == [3.0, 3.5, 4.0]
    assert inference._neural_net.mode == "eval"


def _approved_training_config():
    config = _dataset_config()
    config["dataset_ready_for_training"] = True
    config["network_recipe"]["training_hyperparameters_approved"] = True
    config["training_hyperparameters"] = {
        "approved": True,
        "authorization": "synthetic recipe approval",
        "augmentation_count": 1,
        "augmentation_seed": 17,
        "seed": 23,
        "learning_rate": 1e-3,
        "batch_size": 2,
        "epochs": 2,
        "clip_max_norm": 1.0,
        "device": "cpu",
    }
    config["training_execution"] = {
        "approved": True,
        "authorization": "synthetic run approval",
        "budget_consumed": False,
    }
    return config


def test_fit_scenario_constructs_adam_but_fake_epoch_core_does_not_step(monkeypatch):
    config = _approved_training_config()
    constructors = {}

    class FakeGenerator:
        def __init__(self, *, device):
            constructors["generator_device"] = device

        def manual_seed(self, seed):
            constructors["generator_seed"] = seed

    class FakeNetwork:
        def to(self, device):
            constructors["network_device"] = device
            return self

        def parameters(self):
            return (object(),)

    class FakeAdam:
        def __init__(self, parameters, *, lr):
            constructors["adam_parameters"] = tuple(parameters)
            constructors["adam_lr"] = lr

        def step(self):
            pytest.fail("the fake construction test must not perform optimizer updates")

    torch_module = ModuleType("torch")
    torch_module.Generator = FakeGenerator
    torch_module.manual_seed = lambda seed: constructors.update(torch_seed=seed)
    torch_module.as_tensor = lambda values, dtype=None: np.asarray(values)
    torch_module.float32 = np.float32
    torch_module.optim = type("Optim", (), {"Adam": FakeAdam})

    class FakePrior:
        def __init__(self, *, generator):
            constructors["prior_generator"] = generator

    prior_module = ModuleType("calibration.joule_mj1_7d_prior")
    prior_module.JouleMj1SevenDPrior = FakePrior
    monkeypatch.setitem(sys.modules, "calibration.joule_mj1_7d_prior", prior_module)
    monkeypatch.setitem(sys.modules, "torch", torch_module)

    class FakeInference:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self._device = kwargs["device"]
            self._prior = kwargs["prior"]
            self._round = 0
            constructors["inference"] = self

    inference_module = ModuleType("sbi.inference")
    inference_module.NPE_C = FakeInference
    monkeypatch.setitem(sys.modules, "sbi", ModuleType("sbi"))
    monkeypatch.setitem(sys.modules, "sbi.inference", inference_module)

    builder_calls = {}
    def generic_builder(spec):
        builder_calls.update(spec)
        return lambda theta, x: FakeNetwork()

    generic_module = ModuleType("calibration.sbi_0p1c_posterior")
    generic_module.build_network_builder = generic_builder
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", generic_module)
    monkeypatch.setattr(training, "_training_loader", lambda *_args, **_kwargs: [object(), object()])

    def fake_epochs(inference, loader, *_args, **kwargs):
        constructors["epoch_round"] = inference._round
        constructors["loader"] = loader
        return [{"train_nll": 1.25, "external_validation_nll": 1.75}]

    monkeypatch.setattr(training, "_train_epochs", fake_epochs)
    values = np.zeros((2, 7), dtype=np.float32)
    conditions = np.zeros((2, 488), dtype=np.float32)

    network, records, steps = training._fit_scenario(
        config, "base", values, conditions, values[:1], conditions[:1]
    )

    assert isinstance(network, FakeNetwork)
    assert records[0]["external_validation_nll"] == 1.75
    assert steps == 2
    assert constructors["generator_device"] == "cpu"
    assert constructors["generator_seed"] == config["training_hyperparameters"]["seed"]
    assert constructors["adam_lr"] == config["training_hyperparameters"]["learning_rate"]
    assert constructors["network_device"] == "cpu"
    assert constructors["epoch_round"] == 0
    assert builder_calls["embedding"]["input_dim"] == 488


def test_train_posterior_stages_three_scenarios_with_fake_fit_and_saver(tmp_path, monkeypatch):
    config = _approved_training_config()
    source, _ = _candidate_source(tmp_path, config)
    dataset_root = tmp_path / "frozen"
    training.freeze_candidate_dataset(source, dataset_root, config=config)
    fits, saves = [], []

    class FakeNetwork:
        pass

    def fake_fit(payload, scenario, train_theta, train_x, validation_theta, validation_x, *,
                 on_epoch=None, n_train_candidates=None):
        fits.append((scenario, train_theta.copy(), train_x.copy(), validation_theta.copy(), validation_x.copy()))
        record = {"epoch": 1, "epochs": 2, "train_nll": 2.0, "external_validation_nll": 3.0,
                  "elapsed_seconds": 0.1, "optimizer_steps": 1}
        on_epoch(record)
        return FakeNetwork(), [record], 1

    def fake_save(output_dir, **kwargs):
        output_dir.mkdir(parents=True)
        (output_dir / "metadata.json").write_text(json.dumps({"scenario": kwargs["scenario"]}),
                                                  encoding="utf-8")
        saves.append((output_dir.name, kwargs))

    from calibration import joule_mj1_7d_posterior as posterior

    monkeypatch.setattr(training, "_fit_scenario", fake_fit)
    monkeypatch.setattr(posterior, "save_seven_d_posterior", fake_save)
    output_dir = tmp_path / "published-training"

    result = training.train_posterior(dataset_root, output_dir, config=config)

    assert [record[0] for record in fits] == ["low", "base", "high"]
    assert [scenario for scenario, _ in saves] == ["low", "base", "high"]
    for scenario, kwargs in saves:
        assert kwargs["scenario"] == scenario
        assert kwargs["trainer_metadata"]["train_candidate_ids"] == [37]
        assert kwargs["trainer_metadata"]["validation_candidate_ids"] == [5]
        assert kwargs["trainer_metadata"]["last_epoch_weights_kept"] is True
        assert kwargs["trainer_metadata"]["external_validation_nll"] == 3.0
    assert set(result["scenarios"]) == {"low", "base", "high"}
    assert set(result["files_sha256"]) == {
        "README.md", "epochs.jsonl", "low/metadata.json", "base/metadata.json", "high/metadata.json",
    }
    assert (output_dir / "training_manifest.json").is_file()
    assert (output_dir / "README.md").is_file()

    monkeypatch.setattr(training, "load_frozen_candidate_dataset", lambda *_args, **_kwargs: pytest.fail(
        "an existing output should be rejected before dataset reads"
    ))
    with pytest.raises(FileExistsError, match="overwrite"):
        training.train_posterior(dataset_root, output_dir, config=config)


def test_failed_training_retains_traceback_progress_and_completed_scenario(tmp_path, monkeypatch):
    config = _approved_training_config()
    source, _ = _candidate_source(tmp_path, config)
    dataset_root = tmp_path / "frozen"
    training.freeze_candidate_dataset(source, dataset_root, config=config)

    class FakeNetwork:
        pass

    def fake_fit(payload, scenario, train_theta, train_x, validation_theta, validation_x, *,
                 on_epoch=None, n_train_candidates=None):
        if scenario == "base":
            raise RuntimeError("synthetic second-scenario failure")
        record = {"epoch": 1, "epochs": 2, "train_nll": 2.0, "external_validation_nll": 3.0,
                  "elapsed_seconds": 0.1, "optimizer_steps": 1}
        on_epoch(record)
        return FakeNetwork(), [record], 1

    def fake_save(output_dir, **kwargs):
        output_dir.mkdir(parents=True)
        (output_dir / "metadata.json").write_text(json.dumps({"scenario": kwargs["scenario"]}),
                                                  encoding="utf-8")

    from calibration import joule_mj1_7d_posterior as posterior

    monkeypatch.setattr(training, "_fit_scenario", fake_fit)
    monkeypatch.setattr(posterior, "save_seven_d_posterior", fake_save)
    output_dir = tmp_path / "failed-training"
    failed_dir = tmp_path / "failed-training.failed"

    with pytest.raises(RuntimeError, match="synthetic second-scenario failure"):
        training.train_posterior(dataset_root, output_dir, config=config)

    failure = json.loads((failed_dir / "failure.json").read_text(encoding="utf-8"))
    assert failure["status"] == "training_failed"
    assert "synthetic second-scenario failure" in failure["traceback"]
    assert failure["failed_scenario"] == "base"
    assert failure["completed_scenarios"] == ["low"]
    assert failure["optimizer_updates_may_have_occurred"] is True
    assert failure["resume_supported"] is False
    assert (failed_dir / "low" / "metadata.json").is_file()
    assert len((failed_dir / "epochs.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert not output_dir.exists()

    monkeypatch.setattr(training, "load_frozen_candidate_dataset", lambda *_args, **_kwargs: pytest.fail(
        "a failed execution authorization must not be reused"
    ))
    with pytest.raises(FileExistsError, match="failed training evidence"):
        training.train_posterior(dataset_root, output_dir, config=config)


def test_conditional_nll_uses_actual_partial_batch_count_and_rejects_broadcast_shape():
    torch = pytest.importorskip("torch")

    class FakeNetwork:
        def eval(self):
            return self

        def log_prob(self, theta, condition):
            return torch.full((len(theta),), -2.0, dtype=torch.float32)

    theta = np.zeros((3, 7), dtype=np.float32)
    condition = np.zeros((3, 488), dtype=np.float32)
    assert training._conditional_nll(
        FakeNetwork(), theta, condition, device="cpu", batch_size=2
    ) == pytest.approx(2.0)

    class BroadcastNetwork(FakeNetwork):
        def log_prob(self, theta, condition):
            return torch.zeros((len(theta), len(theta)), dtype=torch.float32)

    with pytest.raises(ValueError, match="one value per held row"):
        training._conditional_nll(BroadcastNetwork(), theta[:2], condition[:2], device="cpu", batch_size=2)


def test_training_loader_does_not_drop_partial_batch():
    torch = pytest.importorskip("torch")
    loader = training._training_loader(
        np.zeros((3, 7), dtype=np.float32), np.zeros((3, 488), dtype=np.float32), 2
    )

    assert loader.drop_last is False
    assert sum(len(batch[0]) for batch in loader) == 3
