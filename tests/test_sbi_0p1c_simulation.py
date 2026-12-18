import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from identification_11d.startpoint_prior import domain_diagnostics
from identification_11d.startpoint_simulation import ForwardModelFailure, prepare_simulations, run_shard, collect_simulations


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/sbi_0p1c_prior.json"
BUDGET = ROOT / "configs/sbi_0p1c_simulation.json"


@pytest.fixture
def frozen(tmp_path):
    budget = json.loads(BUDGET.read_text())
    budget.update(candidate_count=12, shard_size=4, max_proposals=4096)
    path = tmp_path / "budget.json"
    path.write_text(json.dumps(budget))
    prepare_simulations(BASE, path, tmp_path / "run")
    return tmp_path / "run/11d-simulations"


def success(theta, config, budget):
    trace = pd.DataFrame({"time_s": [0., 1., 1., 2.], "capacity_ah": [0., .1, .1, .11],
                          "voltage_v": [4., 2.5, 2.5, 2.5], "current_a": [-.35, -.35, -.35, -.175],
                          "phase": ["cc", "cc", "cv", "cv"]})
    return {"trace": trace, "observation": np.full((100, 2), theta[7], dtype=np.float32),
            "diagnostics": {"synthetic_no_solve": True, "endpoint_capacity_ah": .11}}


def test_prepare_freezes_joint_prior_source_hashes_and_disjoint_shards(frozen):
    manifest = json.loads((frozen / "manifest.json").read_text())
    config = json.loads((frozen / "base_config.json").read_text())
    theta = np.load(frozen / "candidates_11.npy")
    assert theta.shape == (12, 11) and domain_diagnostics(theta, config)["valid"].all()
    assert manifest["shards"] == [[0, 4], [4, 8], [8, 12]]
    assert manifest["simulation_started"] is False
    assert manifest["sampling"]["solver_success_conditioned"] is False
    assert "src/identification_11d/startpoint_simulation.py" in manifest["source_sha256"]
    assert not list(frozen.rglob("*.result.json"))


@pytest.mark.parametrize("field,value", [("replace_failed_candidates", True),
                                         ("training_allowed", True), ("validation_fraction", .2),
                                         ("shard_size", 0), ("candidate_count", 50001),
                                         ("scope", "DFN_forward_diagnostic_only")])
def test_prepare_rejects_wrong_budget_and_cannot_reuse_diagnostic_scope(tmp_path, field, value):
    budget = json.loads(BUDGET.read_text())
    budget[field] = value
    path = tmp_path / "wrong.json"
    path.write_text(json.dumps(budget))
    with pytest.raises(ValueError):
        prepare_simulations(BASE, path, tmp_path / "run")
    assert not (tmp_path / "run/11d-simulations").exists()


def test_completed_and_failed_attempts_are_not_replayed_and_full_trace_is_retained(frozen):
    calls = []
    def runner(theta, config, budget):
        calls.append(theta.copy())
        if len(calls) == 2:
            raise ForwardModelFailure("synthetic solver failure")
        return success(theta, config, budget)
    report = run_shard(frozen, 0, runner=runner)
    assert len(calls) == 4 and report["completed_count"] == 3 and report["forward_failed_count"] == 1
    run_shard(frozen, 0, runner=lambda *args: pytest.fail("attempt replayed"))
    records = sorted((frozen / "shards/000").glob("*.result.json"))
    assert len(records) == 4
    failed = json.loads(records[1].read_text())
    assert failed["status"] == "forward_failed" and "ForwardModelFailure" in failed["traceback"]
    assert not (frozen / "shards/000/000001.npz").exists()
    with np.load(frozen / "shards/000/000000.npz", allow_pickle=False) as data:
        assert data["observation"].shape == (100, 2)
        assert data["trace_numeric"].shape[0] == 4  # CC/CV boundary preserved.
        assert data["trace_phase"].tolist() == ["cc", "cc", "cv", "cv"]


def test_interruption_consumes_the_claim_without_repeating_forward(frozen):
    calls = []
    def interrupted(theta, config, budget):
        calls.append(theta.copy())
        if len(calls) == 2:
            raise KeyboardInterrupt()
        return success(theta, config, budget)
    with pytest.raises(KeyboardInterrupt):
        run_shard(frozen, 0, runner=interrupted)
    assert len(calls) == 2
    run_shard(frozen, 0, runner=lambda *args: calls.append(args[0].copy()) or success(*args))
    assert len(calls) == 4
    record = json.loads((frozen / "shards/000/000001.result.json").read_text())
    assert record["status"] == "interrupted" and record["traceback"] is None
    assert not (frozen / "shards/000/000001.npz").exists()


def test_configuration_error_aborts_without_disguising_remaining_candidates(frozen):
    def bad(*args):
        raise KeyError("missing parameter")
    report = run_shard(frozen, 0, runner=bad)
    assert report["status"] == "aborted_configuration_error" and report["pending_count"] == 3
    assert report["configuration_error_count"] == 1
    run_shard(frozen, 0, runner=lambda *args: pytest.fail("fatal shard continued"))
    assert len(list((frozen / "shards/000").glob("*.claim.json"))) == 1


def test_collect_requires_every_terminal_id_and_splits_only_successes(frozen):
    run_shard(frozen, 2, runner=success)
    with pytest.raises(ValueError, match="unfinished"):
        collect_simulations(frozen)
    calls = []
    def runner(theta, config, budget):
        calls.append(theta.copy())
        if len(calls) == 1:
            raise ForwardModelFailure("synthetic failure")
        return success(theta, config, budget)
    run_shard(frozen, 0, runner=runner)
    run_shard(frozen, 1, runner=success)
    report = collect_simulations(frozen)
    assert report["candidate_count"] == 12 and report["completed_count"] == 11
    assert report["training_count"] == 9 and report["validation_count"] == 2
    assert report["forward_failed_count"] == 1 and report["training_started"] is False
    with np.load(frozen / "dataset/completed_samples.npz") as data:
        assert data["theta"].shape == (11, 11) and data["observations"].shape == (11, 100, 2)
        ids = data["candidate_ids"]
        assert 0 not in ids and ids.tolist() == list(range(1, 12))
    train = np.load(frozen / "dataset/train_ids.npy")
    val = np.load(frozen / "dataset/validation_ids.npy")
    assert set(train).isdisjoint(val) and set(train) | set(val) == set(ids)
    expected = np.random.default_rng(20261008).permutation(ids)
    assert np.array_equal(train, expected[:9]) and np.array_equal(val, expected[9:])
    with pytest.raises(FileExistsError):
        collect_simulations(frozen)


@pytest.mark.parametrize("problem", ["candidate_drift", "completed_artifact_drift", "duplicate_id"])
def test_resume_or_collect_refuses_provenance_corruption(frozen, problem):
    for sid in range(3):
        run_shard(frozen, sid, runner=success)
    if problem == "candidate_drift":
        data = np.load(frozen / "candidates_11.npy")
        data[0, 0] += .01
        np.save(frozen / "candidates_11.npy", data)
    elif problem == "completed_artifact_drift":
        (frozen / "shards/000/000000.npz").write_bytes(b"changed")
    else:
        path = frozen / "shards/000/000000.result.json"
        data = json.loads(path.read_text());data["candidate_id"] = 1
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed|identity"):
        collect_simulations(frozen)
    assert not (frozen / "dataset").exists()


def test_all_failed_run_has_empty_arrays_without_fake_curves(frozen):
    def failure(*args):
        raise ForwardModelFailure("synthetic all failed")
    for sid in range(3):
        run_shard(frozen, sid, runner=failure)
    report = collect_simulations(frozen)
    assert report["completed_count"] == report["training_count"] == report["validation_count"] == 0
    assert report["ready_for_training"] is False
    with np.load(frozen / "dataset/completed_samples.npz") as data:
        assert data["theta"].shape == (0, 11) and data["observations"].shape == (0, 100, 2)


def test_io_failure_never_replays_a_claimed_forward(frozen, monkeypatch):
    import identification_11d.startpoint_simulation as module
    calls = []
    original = module._write_npz
    monkeypatch.setattr(module, "_write_npz", lambda *a, **kw: (_ for _ in ()).throw(OSError("synthetic disk error")))
    with pytest.raises(OSError, match="disk error"):
        run_shard(frozen, 0, runner=lambda *a: calls.append(a[0].copy()) or success(*a))
    monkeypatch.setattr(module, "_write_npz", original)
    run_shard(frozen, 0, runner=lambda *a: calls.append(a[0].copy()) or success(*a))
    assert len(calls) == 4
    assert json.loads((frozen / "shards/000/000000.result.json").read_text())["status"] == "interrupted"


def test_same_shard_cannot_be_run_concurrently(frozen):
    import fcntl
    directory = frozen / "shards/000"
    directory.mkdir(parents=True)
    with (directory / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already running"):
            run_shard(frozen, 0, runner=lambda *a: pytest.fail("concurrent solve"))


def test_prepare_refuses_existing_run_and_storage_failure(tmp_path, monkeypatch):
    import identification_11d.startpoint_simulation as module
    budget = json.loads(BUDGET.read_text());budget.update(candidate_count=2, max_proposals=4096)
    path = tmp_path / "budget.json";path.write_text(json.dumps(budget))
    prepare_simulations(BASE, path, tmp_path / "run")
    with pytest.raises(FileExistsError):
        prepare_simulations(BASE, path, tmp_path / "run")
    monkeypatch.setattr(module.shutil, "disk_usage", lambda p: type("Disk", (), {"free": 0})())
    with pytest.raises(OSError, match="free space"):
        prepare_simulations(BASE, path, tmp_path / "new")
    assert not (tmp_path / "new/11d-simulations").exists()


def test_lab_probe_failure_falls_back_before_any_forward(tmp_path, monkeypatch):
    import identification_11d.startpoint_simulation as module
    budget = json.loads(BUDGET.read_text());budget.update(candidate_count=2, max_proposals=4096)
    path = tmp_path / "budget.json";path.write_text(json.dumps(budget))
    original = module._probe_storage
    def probe(directory, minimum):
        if directory.is_relative_to(Path("/data/lab")):
            raise PermissionError("synthetic lab unavailable")
        return original(directory, minimum)
    monkeypatch.setattr(module, "_probe_storage", probe)
    monkeypatch.setenv("BETABATTERY_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("BETABATTERY_LAB_SIMULATION_ROOT", "/data/lab")
    with pytest.warns(RuntimeWarning, match="fallback"):
        report = prepare_simulations(BASE, path, Path("/data/lab/simulation/BetaBattery/run_fixture"))
    assert report["storage"]["lab_fallback_used"] is True
    assert Path(report["run_root"]) == tmp_path / "results/11d-simulations/run_fixture"
    assert not (Path(report["run_root"]) / "shards").exists()


def test_invalid_observation_aborts_instead_of_emitting_wrong_training_shape(frozen):
    def bad(*args):
        result = success(*args);result["observation"] = np.zeros(100, dtype=np.float32)
        return result
    report = run_shard(frozen, 0, runner=bad)
    assert report["configuration_error_count"] == 1 and report["completed_count"] == 0
    assert not list((frozen / "shards/000").glob("*.npz"))


def test_lost_terminal_commit_keeps_artifact_but_never_promotes_or_retries_it(frozen, monkeypatch):
    import identification_11d.startpoint_simulation as module
    original = module._write_json
    calls = []
    def lose_terminal(path, data):
        if path.name == "000000.result.json":
            raise OSError("synthetic terminal commit failure")
        return original(path, data)
    monkeypatch.setattr(module, "_write_json", lose_terminal)
    with pytest.raises(OSError):
        run_shard(frozen, 0, runner=lambda *a: calls.append(a[0].copy()) or success(*a))
    assert (frozen / "shards/000/000000.npz").exists()
    monkeypatch.setattr(module, "_write_json", original)
    report = run_shard(frozen, 0, runner=lambda *a: calls.append(a[0].copy()) or success(*a))
    assert report["interrupted_count"] == 1 and len(calls) == 4
    for sid in (1, 2):
        run_shard(frozen, sid, runner=success)
    collect_simulations(frozen)
    with np.load(frozen / "dataset/completed_samples.npz") as data:
        assert 0 not in data["candidate_ids"]
