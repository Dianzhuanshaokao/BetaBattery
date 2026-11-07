"""40511 does not pass the engineering release gate. A larger synthetic record can."""

import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

from calibration import joule_mj1_7d_training as training
from calibration.joule_mj1_7d_training_release import (
    capacity_limits,
    evaluate_training_release,
    nll_gap_report,
    run_release_epoch_loop,
    scheduled_network_recipe,
)
from scripts.joule_mj1_7d_train_release import main as train_release_main
from tests.test_joule_mj1_7d_training import _approved_training_config


# Cited from the diagnostic bundle
# results/.../40511/base_metadata.json trainer_metadata and base_dataset_manifest.json.
# These are historical pilot outputs, not new measurements.
TRAIN_40511 = -32.678741455078125
VAL_40511 = 47.3087215423584
BEST_TRAIN_40511 = -9.161498939990997
BEST_VAL_40511 = 20.936235427856445
EPOCH1_VAL_40511 = 21.143189430236816


def _pilot_40511_record():
    return {
        "train_candidate_ids": [1, 2, 3, 4, 6],
        "validation_candidate_ids": [7],
        "augmentation_after_split": True,
        "generator_fingerprints": ["40196_legacy_voltage_format_g"],
        "failure_selection_effect_recorded": True,
        "z_score_fit_on_train_only": True,
        "early_stopping_enabled": False,
        "early_stop_patience": None,
        "weight_decay": None,
        "hidden_features": 128,
        "num_transforms": 5,
        "embedding_num_hiddens": 128,
        "selected_train_nll": TRAIN_40511,
        "selected_validation_nll": VAL_40511,
    }


def _passing_record():
    record = _pilot_40511_record()
    record.update({
        "train_candidate_ids": list(range(8, 40)),
        "validation_candidate_ids": list(range(40, 48)),
        "generator_fingerprints": ["cell1_rpt100_draw942_fresh_phi_no_native_continuation"],
        "early_stopping_enabled": True,
        "early_stop_patience": 20,
        "weight_decay": 1e-4,
        "hidden_features": 32,
        "num_transforms": 3,
        "embedding_num_hiddens": 32,
        "selected_train_nll": 1.0,
        "selected_validation_nll": 4.0,
        "selected_epoch": 5,
    })
    return record


def test_epoch_one_selection_fails_the_release_gate():
    record = _passing_record()
    record["selected_epoch"] = 1
    report = evaluate_training_release(record)
    assert report["training_release_allowed"] is False
    assert "validation_improvement" in report["reasons"]


def test_40511_base_pilot_fails_the_release_gate_for_size_stopping_and_gap():
    report = evaluate_training_release(_pilot_40511_record())
    final_gap = nll_gap_report(TRAIN_40511, VAL_40511)
    best_gap = nll_gap_report(BEST_TRAIN_40511, BEST_VAL_40511)

    assert report["training_release_allowed"] is False
    assert report["scientific_acceptance"] is False
    assert report["parameter_truth_available"] is False
    assert report["verdict_emitted"] is False
    assert report["dataset_identity"] == "joule_adapted"
    assert {
        "train_candidate_count",
        "validation_candidate_count",
        "excluded_generator_fingerprint",
        "early_stopping",
        "weight_decay",
        "hidden_features",
        "validation_nll_gap",
    } <= set(report["reasons"])
    assert final_gap["within_cap"] is False
    assert best_gap["within_cap"] is False
    assert best_gap["gap_nats"] == pytest.approx(BEST_VAL_40511 - BEST_TRAIN_40511)
    assert EPOCH1_VAL_40511 > BEST_VAL_40511


def test_gap_cap_is_five_nats_and_a_wide_split_can_pass():
    assert nll_gap_report(0.0, 5.0)["within_cap"] is True
    assert nll_gap_report(0.0, 5.0 + 1e-6)["within_cap"] is False
    report = evaluate_training_release(_passing_record())

    assert report["training_release_allowed"] is True
    assert report["scientific_acceptance"] is False
    assert report["reasons"] == []


def test_capacity_schedule_keeps_the_registered_width_for_large_samples_only():
    reduced = capacity_limits(32)
    mid = capacity_limits(64)
    full = capacity_limits(128)
    recipe = {
        "hidden_features": 128,
        "num_transforms": 5,
        "embedding": {"kind": "fc", "num_hiddens": 128, "output_dim": 64},
    }

    assert reduced["hidden_features"] == mid["hidden_features"] == 32
    assert reduced["num_transforms"] == 3
    assert full["full_capacity"] is True
    scheduled = scheduled_network_recipe(recipe, 32)
    assert scheduled["hidden_features"] == 32
    assert scheduled["embedding"]["num_hiddens"] == 32
    assert recipe["hidden_features"] == 128


def test_early_stopping_restores_the_strict_validation_minimum():
    values = [(4.0, 5.0), (3.0, 4.0), (2.0, 3.0)] + [(1.0, 6.0)] * 5
    cursor = {"n": 0}
    state = {"epoch": None}

    def train_one_epoch():
        return None

    def evaluate():
        pair = values[cursor["n"]]
        cursor["n"] += 1
        return pair

    def capture_state():
        return cursor["n"]

    def restore_state(saved):
        state["epoch"] = saved

    records, selected = run_release_epoch_loop(
        train_one_epoch,
        evaluate,
        epochs=8,
        patience=5,
        steps_per_epoch=1,
        capture_state=capture_state,
        restore_state=restore_state,
    )

    assert selected == 2
    assert records[selected]["external_validation_nll"] == 3.0
    assert records[selected]["train_nll"] == 2.0
    assert state["epoch"] == 3
    assert len(records) == 8


def test_equal_validation_nll_does_not_reset_patience():
    cursor = {"n": 0}

    def evaluate():
        cursor["n"] += 1
        return (float(cursor["n"]), 1.0)

    records, selected = run_release_epoch_loop(
        lambda: None,
        evaluate,
        epochs=8,
        patience=5,
        steps_per_epoch=2,
        capture_state=lambda: "first",
        restore_state=lambda _state: None,
    )

    assert len(records) == 6
    assert selected == 0
    assert records[0]["optimizer_steps"] == 2


def test_release_precheck_stops_train_posterior_before_the_optimizer(tmp_path, monkeypatch):
    config = _approved_training_config()
    hyper = config["training_hyperparameters"]
    hyper.update({
        "refuse_unless_release_precheck": True,
        "restore_best_validation_epoch": True,
        "use_capacity_schedule": True,
        "early_stop_patience": 20,
        "weight_decay": 1e-4,
    })
    config["dataset_policy"].update({
        "candidate_ids": [1, 2],
        "train_candidate_ids": [1],
        "validation_candidate_ids": [2],
        "generator_fingerprint": "cell1_rpt100_draw942_fresh_phi_no_native_continuation",
    })

    def fail_fit(*_args, **_kwargs):
        raise AssertionError("optimizer path was reached")

    monkeypatch.setattr(training, "_fit_scenario", fail_fit)
    monkeypatch.setattr(training, "load_frozen_candidate_dataset", lambda *_args, **_kwargs: {
        "manifest_sha256": "a" * 64,
        "candidate_ids": [1, 2],
        "manifest": {"failure_selection_effect": {
            "selection_conditioned_on_success": True,
            "failed_candidate_ids": [5],
        }},
        "theta_log10": np.zeros((2, 7)),
        "predicted_difference_488": np.zeros((2, 488)),
    })

    with pytest.raises(PermissionError, match="train_candidate_count"):
        training.train_posterior(tmp_path / "dataset", tmp_path / "out", config=config)

    assert not (tmp_path / "out").exists()


def test_restore_path_uses_the_release_loop_and_not_the_fixed_last_epoch(monkeypatch):
    config = _approved_training_config()
    config["training_hyperparameters"].update({
        "restore_best_validation_epoch": True,
        "early_stop_patience": 5,
        "weight_decay": 1e-4,
    })
    constructors = {}

    class FakeGenerator:
        def __init__(self, *, device):
            constructors["device"] = device

        def manual_seed(self, seed):
            constructors["seed"] = seed

    class FakeNetwork:
        def to(self, device):
            return self

        def parameters(self):
            return (object(),)

        def state_dict(self):
            return {"w": 1}

        def load_state_dict(self, state):
            constructors["restored"] = state

        def train(self):
            pass

        def eval(self):
            pass

    class FakeAdam:
        def __init__(self, parameters, *, lr, weight_decay=0.0):
            constructors["weight_decay"] = weight_decay
            constructors["lr"] = lr

    torch_module = ModuleType("torch")
    torch_module.Generator = FakeGenerator
    torch_module.manual_seed = lambda seed: None
    torch_module.as_tensor = lambda values, dtype=None: np.asarray(values)
    torch_module.float32 = np.float32
    torch_module.optim = type("Optim", (), {"Adam": FakeAdam})
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "sbi", ModuleType("sbi"))
    inference_module = ModuleType("sbi.inference")

    class FakeInference:
        def __init__(self, **kwargs):
            self._device = kwargs["device"]
            self._prior = kwargs["prior"]
            self._round = 0

    inference_module.NPE_C = FakeInference
    monkeypatch.setitem(sys.modules, "sbi.inference", inference_module)
    prior_module = ModuleType("calibration.joule_mj1_7d_prior")
    prior_module.JouleMj1SevenDPrior = lambda *, generator: generator
    monkeypatch.setitem(sys.modules, "calibration.joule_mj1_7d_prior", prior_module)
    generic = ModuleType("calibration.sbi_0p1c_posterior")
    generic.build_network_builder = lambda spec: (lambda theta, x: FakeNetwork())
    monkeypatch.setitem(sys.modules, "calibration.sbi_0p1c_posterior", generic)
    monkeypatch.setattr(training, "_training_loader", lambda *_args, **_kwargs: [object()])
    monkeypatch.setattr(training, "_train_epochs", lambda *_args, **_kwargs: pytest.fail("fixed last epoch"))

    def fake_loop(train_one_epoch, evaluate, **kwargs):
        constructors["captured"] = kwargs["capture_state"]()
        kwargs["restore_state"](constructors["captured"])
        return ([{
            "epoch": 1,
            "epochs": kwargs["epochs"],
            "train_nll": 1.0,
            "external_validation_nll": 2.0,
            "elapsed_seconds": 0.0,
            "optimizer_steps": kwargs["steps_per_epoch"],
        }], 0)

    monkeypatch.setattr(training, "run_release_epoch_loop", fake_loop)
    zeros = np.zeros((2, 7), dtype=np.float32)
    conditions = np.zeros((2, 488), dtype=np.float32)

    _network, records, steps = training._fit_scenario(
        config, "base", zeros, conditions, zeros[:1], conditions[:1],
    )

    assert records[0]["selected_for_weights"] is True
    assert constructors["weight_decay"] == 1e-4
    assert constructors["restored"] == {"w": 1}
    assert steps == 1


def test_default_training_contract_refuses_before_the_trainer(tmp_path):
    code = train_release_main([
        "--config", "configs/joule_mj1_7d_posterior.json",
        "--dataset-root", str(tmp_path / "dataset"),
        "--output-dir", str(tmp_path / "out"),
    ])
    payload = json.loads(Path("configs/joule_mj1_7d_posterior.json").read_text(encoding="utf-8"))

    assert code == 2
    assert payload["training_release"]["execution_approved"] is False
    assert payload["training_execution"]["approved"] is False
    assert not (tmp_path / "out").exists()
