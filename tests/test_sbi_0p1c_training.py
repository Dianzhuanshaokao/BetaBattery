import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_prior import sample_prior
from calibration.sbi_0p1c_training import (_all_rows_loader, resolve_dataset_root, train_flow, train_posterior,
                                           validate_training_config)

ROOT = Path(__file__).resolve().parents[1]
DATASET_FILES = ("completed_samples.npz", "train_ids.npy", "validation_ids.npy", "attempts.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_dataset(directory, *, count=16, train_count=13):
    """A tiny success-conditioned dataset whose coordinates really are in the physical region.

    Candidate ids are deliberately non-contiguous, as they are in the real frozen dataset:
    only the subset of the 50,000 candidates whose forward solve terminated successfully
    survives, so the ids used here are the ones that leave gaps.
    """
    directory.mkdir(parents=True, exist_ok=True)
    config = load_config(ROOT / "configs/sbi_0p1c_physical_prior.json")
    theta, _ = sample_prior(config, count, seed=3, max_proposals=200000)
    ids = np.arange(count, dtype=np.int64) * 7 + 3
    observations = np.random.default_rng(0).random((count, 100, 2)).astype(np.float32)
    np.savez_compressed(directory / "completed_samples.npz", candidate_ids=ids, theta=theta, observations=observations)
    np.save(directory / "train_ids.npy", ids[:train_count].copy())
    np.save(directory / "validation_ids.npy", ids[train_count:].copy())
    (directory / "attempts.json").write_text(json.dumps({"schema_version": 1, "attempts": count}))
    files = {name: digest(directory / name) for name in DATASET_FILES}
    manifest = {
        "schema_version": 1, "status": "simulation_dataset_complete", "candidate_count": count,
        "completed_count": count, "forward_failed_count": 0, "training_count": train_count,
        "validation_count": count - train_count, "ready_for_training": True,
        "solver_success_conditioned_dataset": True, "failure_selection_effect": "test fixture",
        "run_manifest_sha256": "0" * 64, "split_seed": 1, "files_sha256": files,
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return directory


@pytest.fixture
def dataset(tmp_path):
    return frozen_dataset(tmp_path / "dataset")


def tiny_training_config(tmp_path, dataset, name="training_config.json", **overrides):
    training = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    training.update(dataset_root=str(dataset), dataset_manifest_sha256=digest(dataset / "manifest.json"),
                    dataset_files_sha256={f: digest(dataset / f) for f in DATASET_FILES},
                    approved=True, training_allowed=True, authorization="unit test, not a human sign-off")
    training["flow"].update(hidden_features=16, num_transforms=2, num_bins=4)
    training["flow"]["embedding"].update(output_dim=8, num_hiddens=16)
    training["training"].update(training_batch_size=4, device="cpu")
    training.update(overrides)
    path = tmp_path / name
    path.write_text(json.dumps(training, indent=2))
    return path


def train(tmp_path, dataset, output="out", *, epochs=2, name="training_config.json", **overrides):
    config = tiny_training_config(tmp_path, dataset, name=name, **overrides)
    return train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", config, tmp_path / output,
                           epochs=epochs), config


def test_training_refuses_unauthorized_configuration_before_touching_output(tmp_path, dataset):
    """The gate is a property of the config the trainer is handed, not of the file it was copied from.

    This builds the unauthorized config explicitly instead of reading the registered one, because
    the registered one is authorized as of the 2026-10-13 sign-off. What is being tested is that a
    config without the triple is refused, and it is refused before any output exists.
    """
    training = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    training.update(dataset_root=str(dataset), dataset_manifest_sha256=digest(dataset / "manifest.json"),
                    dataset_files_sha256={f: digest(dataset / f) for f in DATASET_FILES},
                    approved=False, training_allowed=False, authorization=None)
    path = tmp_path / "unauthorized.json"
    path.write_text(json.dumps(training))
    with pytest.raises(ValueError, match="not authorized"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_registered_recipe_carries_the_sign_off_that_authorizes_it():
    """The registered 200-epoch recipe was signed off on 2026-10-13.

    The sign-off is recorded in the config rather than only in a design note because that config is
    the only thing an ``sbatch`` of the registered recipe reads: the authorization field is what
    makes launching it a deliberate act. If the file loses the triple, the sbatch fails in
    ``validate_training_config`` before a tensor is allocated.
    """
    registered = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    assert registered["approved"] is True and registered["training_allowed"] is True
    assert registered["authorization_scope"] == "registered_recipe"
    authorization = registered["authorization"]
    assert isinstance(authorization, str) and "2026-10-13" in authorization
    assert "sbi_0p1c_trainer.md" in authorization
    assert "2026-10-13" in registered["authorization_note"]


def test_training_requires_a_named_authorizer(tmp_path, dataset):
    path = tiny_training_config(tmp_path, dataset, authorization="   ")
    with pytest.raises(ValueError, match="must name the human"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out")


@pytest.mark.parametrize("mutate,message", [
    (lambda t: t["training"].update(validation_fraction=0.1), "validation_fraction at 0"),
    (lambda t: t["flow"].update(z_score_x="structured"), "z_score_x must be 'none'"),
    (lambda t: t["flow"].update(z_score_theta="none"), "independently"),
    (lambda t: t["flow"]["embedding"].update(input_dim=100), "flattened 200D"),
    (lambda t: t.update(base_config_sha256="0" * 64), "base prior/protocol config changed"),
    (lambda t: t["training"].update(device="tpu"), "device must be"),
])
def test_training_rejects_recipe_drift_before_any_epoch(tmp_path, dataset, mutate, message):
    training = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    training.update(dataset_root=str(dataset), approved=True, training_allowed=True, authorization="unit test")
    mutate(training)
    path = tmp_path / "drifted.json"
    path.write_text(json.dumps(training))
    with pytest.raises(ValueError, match=message):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_training_runs_fixed_epochs_with_registered_drop_last_loader_and_publishes_an_indexed_run(
        tmp_path, dataset):
    manifest, _ = train(tmp_path, dataset, epochs=2)
    run = tmp_path / "out/training"
    assert manifest["status"] == "training_complete"
    assert manifest["files_sha256"] == {name: digest(run / name) for name in manifest["files_sha256"]}
    report = json.loads((run / "training_report.json").read_text())
    assert report["epochs"] == 2 and report["epochs_planned"] == 200
    assert report["epochs_overridden"] is True and report["registered_recipe_reproduced"] is False
    assert manifest["registered_recipe_deviations"] == ["epochs"]
    assert report["device"] == "cpu" and report["device_matches_config"] is True
    assert report["training_example_count"] == 13 and report["validation_example_count"] == 3
    assert report["steps_per_epoch"] == 3 and report["rows_per_epoch"] == 12
    assert report["rows_withheld_from_training"] == 1
    assert report["validation_fraction_config"] == 0
    assert report["sbi_train_entry_point_used"] is False and report["last_epoch_weights_kept"] is True
    assert len(report["train_loss_per_epoch"]) == 2 and all(np.isfinite(report["train_loss_per_epoch"]))
    assert report["real_cells_used_for_training"] is False and report["scientific_acceptance"] is False
    assert (run / "training_config.json").read_bytes() == (tmp_path / "training_config.json").read_bytes()
    assert (run / "base_config.json").read_bytes() == (ROOT / "configs/sbi_0p1c_physical_prior.json").read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", tmp_path / "training_config.json",
                        tmp_path / "out")


def test_a_cuda_recipe_run_on_cpu_is_flagged_not_silently_accepted(tmp_path, dataset):
    """The registered device is cuda; a cpu override must not look like the registered recipe."""
    training = json.loads(tiny_training_config(tmp_path, dataset).read_text())
    training["training"]["device"] = "cuda"
    path = tmp_path / "cuda_recipe.json"
    path.write_text(json.dumps(training))
    manifest = train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out",
                               device="cpu", epochs=1)
    report = json.loads((tmp_path / "out/training/training_report.json").read_text())
    assert report["config_device"] == "cuda" and report["device"] == "cpu"
    assert report["device_matches_config"] is False
    assert manifest["registered_recipe_deviations"] == ["device", "epochs"]


def test_training_is_deterministic_from_the_registered_seed(tmp_path, dataset):
    first, config = train(tmp_path, dataset, output="a", epochs=2)
    second, _ = train(tmp_path, dataset, output="b", epochs=2)
    assert digest(tmp_path / "a/training/estimator.pt") == digest(tmp_path / "b/training/estimator.pt")
    assert first["files_sha256"]["estimator.pt"] == second["files_sha256"]["estimator.pt"]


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


def test_training_refuses_a_dataset_coordinate_outside_the_physical_region(tmp_path, dataset):
    path = dataset / "completed_samples.npz"
    with np.load(path, allow_pickle=False) as data:
        theta, ids, observations = data["theta"], data["candidate_ids"], data["observations"]
    theta = theta.copy()
    theta[0, 0] = 0.0  # 10**0 m^2/s: far outside the sampled box
    np.savez_compressed(path, candidate_ids=ids, theta=theta, observations=observations)
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["files_sha256"]["completed_samples.npz"] = digest(path)
    (dataset / "manifest.json").write_text(json.dumps(manifest, indent=2))
    config = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="left the physical region"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", config, tmp_path / "out", epochs=1)
    assert not (tmp_path / "out").exists()


def test_training_refuses_a_dataset_that_no_longer_matches_its_manifest(tmp_path, dataset):
    with open(dataset / "attempts.json", "ab") as handle:
        handle.write(b" ")
    config = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="frozen dataset file changed"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", config, tmp_path / "out")


def test_training_rejects_an_incomplete_or_selection_blind_dataset(tmp_path, dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    manifest["solver_success_conditioned_dataset"] = False
    (dataset / "manifest.json").write_text(json.dumps(manifest))
    config = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="success-conditioned"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", config, tmp_path / "out")


def test_dataset_root_resolves_relative_to_the_repository():
    assert resolve_dataset_root("results/SBI_0.1C/x") == ROOT / "results/SBI_0.1C/x"
    assert resolve_dataset_root("/tmp/x") == Path("/tmp/x")


def test_validator_accepts_the_registered_contract_without_training(tmp_path, dataset):
    config = tiny_training_config(tmp_path, dataset)
    validate_training_config(ROOT / "configs/sbi_0p1c_physical_prior.json", json.loads(config.read_text()))


def test_train_flow_builds_a_fresh_estimator_without_touching_the_dataset_on_disk(tmp_path, dataset):
    import torch

    from calibration.sbi_0p1c_posterior import build_prior

    config = load_config(ROOT / "configs/sbi_0p1c_physical_prior.json")
    training = json.loads(tiny_training_config(tmp_path, dataset).read_text())
    theta = np.random.default_rng(1).random((9, 11))
    x = np.random.default_rng(2).random((9, 200))
    network, losses, steps, batch_size = train_flow(training["flow"], build_prior(config), theta, x,
                                                    dict(training["training"], max_num_epochs=1,
                                                         learning_rate=1e-3), device="cpu")
    assert len(losses) == 1 and steps == 2 and batch_size == 4
    assert all(torch.isfinite(p).all() for p in network.parameters())
    assert not (tmp_path / "out").exists()


def scoped_config(tmp_path, dataset, scope):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["authorization_scope"] = scope
    path.write_text(json.dumps(training))
    return path


def test_a_smoke_authorization_cannot_cover_the_registered_recipe(tmp_path, dataset):
    """A clearance to poke the cuda path for two epochs is not a clearance to run 200."""
    path = scoped_config(tmp_path, dataset, "smoke")
    with pytest.raises(ValueError, match="smoke"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_a_smoke_authorization_covers_an_explicitly_short_run(tmp_path, dataset):
    manifest = train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json",
                               scoped_config(tmp_path, dataset, "smoke"), tmp_path / "out", epochs=1)
    assert manifest["registered_recipe_deviations"] == ["epochs"]


def test_the_smoke_authorization_stops_at_its_cap(tmp_path, dataset):
    """The boundary is pinned here on purpose: five epochs yes, six no."""
    manifest = train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json",
                               scoped_config(tmp_path, dataset, "smoke"), tmp_path / "out", epochs=5)
    assert manifest["registered_recipe_deviations"] == ["epochs"]


@pytest.mark.parametrize("epochs", [6, 50, 199])
def test_a_smoke_authorization_is_not_a_near_full_run(tmp_path, dataset, epochs):
    """Refusing only exactly max_num_epochs would leave 199 epochs of real training authorized."""
    path = scoped_config(tmp_path, dataset, "smoke")
    with pytest.raises(ValueError, match="smoke"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out", epochs=epochs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("epochs", [0, -1])
def test_a_nonpositive_epoch_override_is_refused_before_the_progress_directory_exists(tmp_path, dataset, epochs):
    """Otherwise the run dies inside train_flow and leaves a progress directory that blocks the retry."""
    path = tiny_training_config(tmp_path, dataset)
    with pytest.raises(ValueError, match="epochs must be positive"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out", epochs=epochs)
    assert not (tmp_path / "out").exists()


def test_the_checkpoint_carries_enough_to_rebuild_the_flow_it_snapshots(tmp_path, dataset):
    import torch

    train_with_checkpoint_interval(tmp_path, dataset, interval=1, epochs=2)
    checkpoint = torch.load(tmp_path / "out/training.progress/checkpoint.pt", weights_only=False)
    spec = json.loads((tmp_path / "out/training/estimator_spec.json").read_text())
    assert checkpoint["estimator_spec"] == spec
    assert checkpoint["seed"] == json.loads((tmp_path / "training_config.json").read_text())["training"]["seed"]


@pytest.mark.parametrize("value", ["full", None, True, ""])
def test_training_config_requires_a_known_authorization_scope(tmp_path, dataset, value):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["authorization_scope"] = value
    path.write_text(json.dumps(training))
    with pytest.raises(ValueError, match="authorization_scope"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out", epochs=1)


def train_with_checkpoint_interval(tmp_path, dataset, *, interval, epochs=3, output="out"):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["training"]["checkpoint_every_epochs"] = interval
    path.write_text(json.dumps(training))
    return train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / output, epochs=epochs)


def epoch_records(output):
    return [json.loads(line) for line in (output / "training.progress/epochs.jsonl").read_text().splitlines()]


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
    checkpoint = torch.load(tmp_path / "out/training.progress/checkpoint.pt", weights_only=False)
    assert checkpoint["epoch"] == 3 and checkpoint["optimizer_steps"] == 9
    assert checkpoint["resume_supported"] is False
    published = torch.load(tmp_path / "out/training/estimator.pt", weights_only=False)
    assert set(checkpoint["network_state_dict"]) == set(published)
    assert all(torch.equal(checkpoint["network_state_dict"][name], published[name]) for name in published)


def test_a_checkpoint_is_written_on_the_configured_interval_not_every_epoch(tmp_path, dataset):
    import torch

    train_with_checkpoint_interval(tmp_path, dataset, interval=2, epochs=5)
    checkpoint = torch.load(tmp_path / "out/training.progress/checkpoint.pt", weights_only=False)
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
    assert not (tmp_path / "out/training").exists()
    assert [record["epoch"] for record in epoch_records(tmp_path / "out")] == [1, 2]
    assert torch.load(tmp_path / "out/training.progress/checkpoint.pt",
                      weights_only=False)["epoch"] == 2
    assert "training.progress" in capsys.readouterr().err


def test_training_refuses_to_reuse_a_progress_directory_from_an_earlier_attempt(tmp_path, dataset):
    """The progress directory is the audit trail of one attempt; a retry must not bury it."""
    (tmp_path / "out/training.progress").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="training.progress"):
        train(tmp_path, dataset, epochs=1)
    assert not (tmp_path / "out/training").exists()


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "10", None])
def test_training_config_requires_a_positive_integer_checkpoint_interval(tmp_path, dataset, value):
    path = tiny_training_config(tmp_path, dataset)
    training = json.loads(path.read_text())
    training["training"]["checkpoint_every_epochs"] = value
    path.write_text(json.dumps(training))
    with pytest.raises(ValueError, match="checkpoint_every_epochs"):
        train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", path, tmp_path / "out")


def test_the_progress_directory_stays_outside_the_published_run(tmp_path, dataset):
    manifest, _ = train(tmp_path, dataset, epochs=2)
    run = tmp_path / "out/training"
    assert manifest["files_sha256"] == {name: digest(run / name) for name in manifest["files_sha256"]}
    assert not (run / "epochs.jsonl").exists() and not (run / "checkpoint.pt").exists()
    assert manifest["progress_directory"] == str(tmp_path / "out/training.progress")
    report = json.loads((run / "training_report.json").read_text())
    assert report["progress_directory"] == manifest["progress_directory"]
    assert report["resume_supported"] is False and manifest["resume_supported"] is False


def test_the_training_worker_summarises_a_real_run_without_crashing(tmp_path, dataset, monkeypatch, capsys):
    """Job 37747 trained for two epochs on c3 and then died here, printing a report field
    off the manifest. Nothing exercised the worker's summary path before that."""
    import torch

    manifest, _ = train(tmp_path, dataset, epochs=2)
    spec = importlib.util.spec_from_file_location("training_worker_cli",
                                                 ROOT / "scripts/run_sbi_0p1c_training.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "GPUcompute")
    monkeypatch.setenv("SLURMD_NODENAME", "synthetic_node")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(module, "train_posterior", lambda *args, **kwargs: manifest)
    monkeypatch.setattr(sys, "argv", ["worker"])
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
    from calibration.sbi_0p1c_training import _copy_with_fsync

    source = tmp_path / "source.json"
    source.write_text('{"a": 1}\n')
    destination = tmp_path / "destination.json"
    synced = []
    monkeypatch.setattr("os.fsync", lambda descriptor: synced.append(descriptor))
    _copy_with_fsync(source, destination)
    assert destination.read_bytes() == source.read_bytes()
    assert synced, "the copy must be flushed to disk, not merely closed"


def test_source_hashes_describe_the_tree_training_started_from_not_the_one_it_ended_on(tmp_path, dataset, monkeypatch):
    """A hash taken after training describes a file that never ran -- the 662-vs-663 failure mode.

    ``verify_training_run`` re-hashes the tree and refuses a run whose sources moved on, so the
    recorded value has to be the one the process actually imported, and a mid-run edit has to be
    visible in the artifact rather than silently absorbed into it.
    """
    import calibration.sbi_0p1c_training as training_module

    module_path = tmp_path / "src/fake_module.py"
    module_path.parent.mkdir()
    module_path.write_text("# the version that actually trained\n")
    monkeypatch.setattr(training_module, "ROOT", tmp_path)
    monkeypatch.setattr(training_module, "SOURCE_PATHS", ("src/fake_module.py",))

    original = training_module.train_flow

    def edit_the_source_after_training(*args, **kwargs):
        result = original(*args, **kwargs)
        module_path.write_text("# a version that never ran\n")
        return result

    monkeypatch.setattr(training_module, "train_flow", edit_the_source_after_training)
    train_posterior(ROOT / "configs/sbi_0p1c_physical_prior.json", tiny_training_config(tmp_path, dataset),
                    tmp_path / "out", epochs=1)
    report = json.loads((tmp_path / "out/training/training_report.json").read_text())
    assert report["source_sha256"]["src/fake_module.py"] == hashlib.sha256(
        b"# the version that actually trained\n").hexdigest()
    assert report["source_drift_during_training"] == ["src/fake_module.py"]


def test_a_run_whose_sources_never_moved_records_no_source_drift(tmp_path, dataset):
    train(tmp_path, dataset, epochs=1)
    report = json.loads((tmp_path / "out/training/training_report.json").read_text())
    assert report["source_drift_during_training"] == []


def test_the_registered_training_config_carries_no_field_that_nothing_reads():
    """``validation.run_sbc`` and ``resources`` had no reader at all: a dead switch reads like a
    control that does something, and the sbatch file is the one place the resources really live."""
    registered = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    assert "run_sbc" not in registered["validation"]
    assert "resources" not in registered


def test_the_report_records_which_device_trained_the_flow(tmp_path, dataset):
    """The sbatch prints nvidia-smi into the job log; the artifact has to carry it too, or the
    only record of which card produced these weights is a log file outside the run."""
    train(tmp_path, dataset, epochs=1)
    report = json.loads((tmp_path / "out/training/training_report.json").read_text())
    identity = report["device_identity"]
    assert identity["requested"] == "cpu" and identity["deterministic_algorithms"] is False
    assert "gpu_name" not in identity


def test_device_identity_captures_the_gpu_when_one_is_visible(monkeypatch):
    import torch

    import calibration.sbi_0p1c_training as training_module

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
