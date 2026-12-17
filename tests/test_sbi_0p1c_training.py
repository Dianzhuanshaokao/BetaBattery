import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _isolate_model_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BETABATTERY_MODEL_DIR", str(tmp_path / "model"))

from data_processing.mj1_raw_qv import load_config
from identification_11d.startpoint_prior import sample_prior
from identification_11d.startpoint_training import (_all_rows_loader, resolve_dataset_root, train_flow, train_posterior,
                                           validate_training_config)

ROOT = Path(__file__).resolve().parents[1]
DATASET_FILES = ("completed_samples.npz", "train_ids.npy", "validation_ids.npy", "attempts.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()




def frozen_dataset(directory, *, count=16, train_count=13):
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    theta, _ = sample_prior(config, count, seed=3, max_proposals=200000)
    ids = np.arange(count, dtype=np.int64) * 7 + 3
    observations = np.random.default_rng(0).random((count, 100, 2)).astype(np.float32)
    np.savez_compressed(directory / "completed_samples.npz", candidate_ids=ids, theta=theta, observations=observations)
    np.save(directory / "train_ids.npy", ids[:train_count].copy())
    np.save(directory / "validation_ids.npy", ids[train_count:].copy())
    (directory / "attempts.json").write_text(json.dumps({"schema_version": 1, "attempts": count}))
    manifest = {
        "schema_version": 1, "status": "simulation_dataset_complete", "candidate_count": count,
        "completed_count": count, "forward_failed_count": 0, "training_count": train_count,
        "validation_count": count - train_count, "ready_for_training": True,
        "solver_success_conditioned_dataset": True, "failure_selection_effect": "test fixture",
        "split_seed": 1,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory


@pytest.fixture
def dataset(tmp_path):
    return frozen_dataset(tmp_path / "dataset")


def tiny_training_config(tmp_path, dataset, name="training_config.json", **overrides):
    training = json.loads((ROOT / "configs/sbi_0p1c_posterior.json").read_text())
    training.update(dataset_root=str(dataset))
    training["flow"].update(hidden_features=16, num_transforms=2, num_bins=4)
    training["flow"]["embedding"].update(output_dim=8, num_hiddens=16)
    training["training"].update(training_batch_size=4, device="cpu")
    training.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(training, indent=2))
    return path




def train(tmp_path, dataset, output="out", *, epochs=2, name="training_config.json", **overrides):
    config = tiny_training_config(tmp_path, dataset, name=name, **overrides)
    return train_posterior(ROOT / "configs/sbi_0p1c_prior.json", config, tmp_path / output,
                           epochs=epochs), config












def test_a_cuda_recipe_run_on_cpu_is_flagged_not_silently_accepted(tmp_path, dataset):
    """The registered device is cuda; a cpu override must not look like the registered recipe."""
    training = json.loads(tiny_training_config(tmp_path, dataset).read_text())
    training["training"]["device"] = "cuda"
    path = tmp_path / "cuda_recipe.json"
    path.write_text(json.dumps(training))
    manifest = train_posterior(ROOT / "configs/sbi_0p1c_prior.json", path, tmp_path / "out",
                               device="cpu", epochs=1)
    report = json.loads((tmp_path / "out/11d-training/training_report.json").read_text())
    assert report["config_device"] == "cuda" and report["device"] == "cpu"
    assert report["device_matches_config"] is False
    assert manifest["registered_recipe_deviations"] == ["device", "epochs"]




def test_training_calls_sbis_own_epoch_function_once_per_epoch(tmp_path, dataset, monkeypatch):
    import sbi.inference

    original = sbi.inference.NPE_C._train_epoch
    calls = []

    def spy(self, train_loader, clip_max_norm, loss_args):
        calls.append((train_loader.batch_size, train_loader.drop_last, clip_max_norm))
        return original(self, train_loader, clip_max_norm, loss_args)

    monkeypatch.setattr(sbi.inference.NPE_C, "_train_epoch", spy)
    train(tmp_path, dataset, epochs=3)
    assert calls == [(4, True, 21.0)] * 3


def test_all_rows_loader_matches_sbis_drop_last_subset_recipe():
    import torch

    theta = torch.zeros(13, 11, dtype=torch.float32)
    x = torch.zeros(13, 200, dtype=torch.float32)
    loader = _all_rows_loader(theta, x, 4)
    assert loader.batch_size == 4 and loader.drop_last is True and len(loader) == 3
    batch_theta, batch_x, masks = next(iter(loader))
    assert batch_theta.shape == (4, 11) and batch_x.shape == (4, 200) and bool(masks.all())
    assert _all_rows_loader(theta, x, 64).batch_size == 13




def test_training_rejects_an_incomplete_or_selection_blind_dataset(tmp_path, dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["solver_success_conditioned_dataset"] = False
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    config = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="success-conditioned"):
        train_posterior(ROOT / "configs/sbi_0p1c_prior.json", config, tmp_path / "out")


def test_dataset_root_resolves_relative_to_the_repository():
    assert resolve_dataset_root("results/11d-simulations/x") == ROOT / "results/11d-simulations/x"
    assert resolve_dataset_root("/tmp/x") == Path("/tmp/x")


def test_validator_accepts_the_registered_contract_without_training(tmp_path, dataset):
    config = tiny_training_config(tmp_path, dataset)
    validate_training_config(ROOT / "configs/sbi_0p1c_prior.json", json.loads(config.read_text()))


def test_train_flow_builds_a_fresh_estimator_without_touching_the_dataset_on_disk(tmp_path, dataset):
    import torch

    from identification_11d.startpoint_posterior import build_prior

    config = load_config(ROOT / "configs/sbi_0p1c_prior.json")
    training = json.loads(tiny_training_config(tmp_path, dataset).read_text())
    theta = np.random.default_rng(1).random((9, 11))
    x = np.random.default_rng(2).random((9, 200))
    network, losses, steps, batch_size = train_flow(training["flow"], build_prior(config), theta, x,
                                                    dict(training["training"], max_num_epochs=1,
                                                         learning_rate=1e-3), device="cpu")
    assert len(losses) == 1 and steps == 2 and batch_size == 4
    assert all(torch.isfinite(p).all() for p in network.parameters())
    assert not (tmp_path / "out").exists()












@pytest.mark.parametrize("epochs", [0, -1])
def test_a_nonpositive_epoch_override_is_refused_before_the_progress_directory_exists(tmp_path, dataset, epochs):
    """Otherwise the run dies inside train_flow and leaves a progress directory that blocks the retry."""
    path = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="epochs must be positive"):
        train_posterior(ROOT / "configs/sbi_0p1c_prior.json", path, tmp_path / "out", epochs=epochs)
    assert not (tmp_path / "out").exists()


def test_the_checkpoint_carries_enough_to_rebuild_the_flow_it_snapshots(tmp_path, dataset):
    import torch

    train_with_checkpoint_interval(tmp_path, dataset, interval=1, epochs=2)
    checkpoint = torch.load(tmp_path / "out/11d-training.progress/checkpoint.pt", weights_only=False)
    spec = json.loads((tmp_path / "out/11d-training/estimator_spec.json").read_text())
    assert checkpoint["estimator_spec"] == spec
    assert checkpoint["seed"] == json.loads((tmp_path / "training_config.json").read_text())["training"]["seed"]




def train_with_checkpoint_interval(tmp_path, dataset, *, interval, epochs=3, output="out"):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["training"]["checkpoint_every_epochs"] = interval
    path.write_text(json.dumps(training))
    return train_posterior(ROOT / "configs/sbi_0p1c_prior.json", path, tmp_path / output, epochs=epochs)


def epoch_records(output):
    return [json.loads(line) for line in (output / "11d-training.progress/epochs.jsonl").read_text().splitlines()]


def test_every_epoch_is_logged_live_to_stdout_and_to_a_durable_curve(tmp_path, dataset, capsys):
    """A job that hangs and a job that is training must not look the same in the log."""
    train_with_checkpoint_interval(tmp_path, dataset, interval=2, epochs=3)
    records = epoch_records(tmp_path / "out")
    assert [record["epoch"] for record in records] == [1, 2, 3]
    assert all(np.isfinite(record["loss"]) for record in records)
    assert all(record["elapsed_s"] >= 0.0 for record in records)
    printed = capsys.readouterr().out
    assert "epoch 1/3" in printed and "epoch 3/3" in printed


def test_the_final_checkpoint_holds_the_weights_the_run_publishes(tmp_path, dataset):
    import torch

    train_with_checkpoint_interval(tmp_path, dataset, interval=1, epochs=3)
    checkpoint = torch.load(tmp_path / "out/11d-training.progress/checkpoint.pt", weights_only=False)
    assert checkpoint["epoch"] == 3 and checkpoint["optimizer_steps"] == 9
    assert checkpoint["resume_supported"] is False
    published = torch.load(tmp_path / "model/11D/SBI_0.1C/estimator.pt", weights_only=False)
    assert set(checkpoint["network_state_dict"]) == set(published)
    assert all(torch.equal(checkpoint["network_state_dict"][name], published[name]) for name in published)


def test_a_checkpoint_is_written_on_the_configured_interval_not_every_epoch(tmp_path, dataset):
    import torch

    train_with_checkpoint_interval(tmp_path, dataset, interval=2, epochs=5)
    checkpoint = torch.load(tmp_path / "out/11d-training.progress/checkpoint.pt", weights_only=False)
    assert checkpoint["epoch"] == 4 and checkpoint["optimizer_steps"] == 12
    assert [record["epoch"] for record in epoch_records(tmp_path / "out")] == [1, 2, 3, 4, 5]


def test_a_run_that_dies_midway_leaves_its_curve_and_its_last_checkpoint(tmp_path, dataset, monkeypatch, capsys):
    import sbi.inference
    import torch

    original = sbi.inference.NPE_C._train_epoch
    attempts = []

    def flaky(self, train_loader, clip_max_norm, loss_args):
        attempts.append(1)
        if len(attempts) == 3:
            raise RuntimeError("simulated node death")
        return original(self, train_loader, clip_max_norm, loss_args)

    monkeypatch.setattr(sbi.inference.NPE_C, "_train_epoch", flaky)
    with pytest.raises(RuntimeError, match="simulated node death"):
        train_with_checkpoint_interval(tmp_path, dataset, interval=1, epochs=5)
    assert not (tmp_path / "out/11d-training").exists()
    assert [record["epoch"] for record in epoch_records(tmp_path / "out")] == [1, 2]
    assert torch.load(tmp_path / "out/11d-training.progress/checkpoint.pt",
                      weights_only=False)["epoch"] == 2
    assert "training.progress" in capsys.readouterr().err


def test_training_refuses_to_reuse_a_progress_directory_from_an_earlier_attempt(tmp_path, dataset):
    """The progress directory is the audit trail of one attempt; a retry must not bury it."""
    (tmp_path / "out/11d-training.progress").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="training.progress"):
        train(tmp_path, dataset, epochs=1)
    assert not (tmp_path / "out/11d-training").exists()


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "10", None])
def test_training_config_requires_a_positive_integer_checkpoint_interval(tmp_path, dataset, value):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["training"]["checkpoint_every_epochs"] = value
    path.write_text(json.dumps(training))
    with pytest.raises(ValueError, match="checkpoint_every_epochs"):
        train_posterior(ROOT / "configs/sbi_0p1c_prior.json", path, tmp_path / "out")




def test_the_training_worker_summarises_a_real_run_without_crashing(tmp_path, dataset, monkeypatch, capsys):
    """Job 37747 trained for two epochs on c3 and then died here, printing a report field
    off the manifest. Nothing exercised the worker's summary path before that."""
    import torch
    import identification_11d.startpoint_training as train_mod

    manifest, _ = train(tmp_path, dataset, epochs=2)
    spec = importlib.util.spec_from_file_location("training_worker_cli",
                                                 ROOT / "scripts/startpoint.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "GPUcompute")
    monkeypatch.setenv("SLURMD_NODENAME", "synthetic_node")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(train_mod, "train_posterior", lambda *args, **kwargs: manifest)
    monkeypatch.setattr(sys, "argv", ["sbi_0p1c", "train", "--output-dir", str(tmp_path / "worker_out")])
    capsys.readouterr()  # drop the per-epoch lines the training run above printed
    module.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["epochs"] == 2 and printed["epochs_planned"] == 200
    assert printed["slurm_job_id"] == "synthetic" and printed["node"] == "synthetic_node"
    assert printed["progress_directory"] == manifest["progress_directory"]
    assert printed["registered_recipe_deviations"] == ["epochs"]


def test_training_never_rewrites_the_source_dataset_directory(tmp_path, dataset):
    before = {name: digest(dataset / name) for name in DATASET_FILES}
    entries = sorted(p.name for p in dataset.iterdir())
    train(tmp_path, dataset, epochs=1)
    assert {name: digest(dataset / name) for name in DATASET_FILES} == before
    assert sorted(p.name for p in dataset.iterdir()) == entries
    assert not list((tmp_path / "out").glob(".*staging*"))


def test_the_published_config_copies_are_flushed_before_the_staging_directory_is_renamed(tmp_path, monkeypatch):
    """Closing a file is not the same as writing it: a power cut before the rename must not
    leave an empty base_config.json sitting next to a fully trained estimator."""
    from identification_11d.startpoint_training import _copy_with_fsync

    source = tmp_path / "source.json"
    source.write_text('{"a": 1}\n')
    destination = tmp_path / "destination.json"
    synced = []
    monkeypatch.setattr("os.fsync", lambda descriptor: synced.append(descriptor))
    _copy_with_fsync(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert synced, "the copy must be flushed to disk, not merely closed"






def test_the_registered_training_config_carries_no_field_that_nothing_reads():
    """``validation.run_sbc`` and ``resources`` had no reader at all: a dead switch reads like a
    control that does something, and the sbatch file is the one place the resources really live."""
    registered = json.loads((ROOT / "configs/sbi_0p1c_posterior.json").read_text())
    assert "run_sbc" not in registered["validation"]
    assert "resources" not in registered


def test_the_report_records_which_device_trained_the_flow(tmp_path, dataset):
    """The sbatch prints nvidia-smi into the job log; the artifact has to carry it too, or the
    only record of which card produced these weights is a log file outside the run."""
    train(tmp_path, dataset, epochs=1)
    report = json.loads((tmp_path / "out/11d-training/training_report.json").read_text())
    identity = report["device_identity"]
    assert identity["requested"] == "cpu" and identity["deterministic_algorithms"] is False
    assert "gpu_name" not in identity


def test_device_identity_captures_the_gpu_when_one_is_visible(monkeypatch):
    import torch

    import identification_11d.startpoint_training as training_module

    class Properties:
        total_memory = 12 * 1024 ** 3
        major, minor = 8, 6

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA GeForce RTX 3080 Ti")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: Properties())
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(training_module, "_nvidia_driver_version", lambda: "570.133.07")
    identity = training_module._device_identity("cuda")
    assert identity["gpu_name"] == "NVIDIA GeForce RTX 3080 Ti"
    assert identity["driver_version"] == "570.133.07"
    assert identity["gpu_total_memory_bytes"] == 12 * 1024 ** 3
    assert identity["gpu_compute_capability"] == [8, 6]
