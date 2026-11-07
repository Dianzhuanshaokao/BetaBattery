import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from test_sbi_0p1c_intake import sources
from test_sbi_0p1c_split import real_observations


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def portable_checkout(tmp_path):
    root = tmp_path / "checkout"
    paths = ["scripts/sbi_0p1c.py", "scripts/run_sbi_0p1c_simulation.py", "scripts/run_sbi_0p1c_training.py",
             "slurm/sbi_0p1c_simulation.sbatch", "slurm/sbi_0p1c_training.sbatch",
             "configs/cell_specs/lg_mj1_spec.py",
             "configs/internal/sbi_0p1c.json", "configs/sbi_0p1c_prior.json",
             "configs/internal/sbi_0p1c_real_split.json",
             "configs/sbi_0p1c_simulation.json", "configs/sbi_0p1c_posterior.json",
             "configs/internal/joule_mj1_7d_prior_margins.json",
             "src/degradation/initialization.py", "src/project_paths.py"]
    paths += [f"src/calibration/sbi_0p1c_{name}.py" for name in
              ("intake", "observation", "preparation", "prior", "initial_state", "diagnostics", "region_exploration",
               "split", "dfn_pilot", "simulation", "dataset", "posterior", "training", "posterior_eval")]
    for relative in paths:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    assert not (root / "scratch").exists()
    assert not (root / "data/VITO_MJ1").exists()
    return root


def cli(root, *arguments):
    env = dict(os.environ, PYTHONPATH=f"{root / 'src'}:{root}",
               BETABATTERY_DATA_DIR=str(root / "data"),
               BETABATTERY_RESULTS_DIR=str(root / "results"))
    return subprocess.run([sys.executable, str(root / "scripts/sbi_0p1c.py"), *map(str, arguments)],
                          cwd=root, env=env, text=True, capture_output=True)


def test_real_register_and_prepare_cli_run_without_scratch_or_old_model(portable_checkout, sources):
    data, audit, extracted, output = sources
    root = portable_checkout
    # Historical absolute provenance deliberately points nowhere on this machine.
    verification_path = data / "manifests/joule_discharge_verification.json"
    verification = json.loads(verification_path.read_text())
    verification["archive"] = {"extracted_root": "/absent/historical/scratch"}
    verification_path.write_text(json.dumps(verification))
    arguments = ["--data-root", data, "--source-audit-root", audit,
                 "--extracted-root", extracted, "--output-dir", output]
    result = cli(root, "register", *arguments)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["record_count"] == 2
    result = cli(root, "prepare", *arguments)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["encoded_count"] == 2
    before = (data / "observations/manifest.json").read_bytes()
    result = cli(root, "prepare", *arguments)
    assert result.returncode != 0
    assert "refusing to overwrite" in result.stderr
    assert (data / "observations/manifest.json").read_bytes() == before


def test_cli_requires_explicit_extraction_path_and_does_not_use_historical_default(portable_checkout, sources):
    data, audit, extracted, output = sources
    result = cli(portable_checkout, "register", "--data-root", data,
                 "--source-audit-root", audit, "--output-dir", output)
    assert result.returncode != 0
    assert "--extracted-root is required" in result.stderr
    assert not output.exists()


def test_cli_still_verifies_volumes_and_members_before_publishing(portable_checkout, sources):
    data, audit, extracted, output = sources
    volume = data / "raw/discharge/discharge.vol1.egg"
    original = volume.read_bytes()
    volume.write_bytes(b"changed")
    args = ["--data-root", data, "--source-audit-root", audit,
            "--extracted-root", extracted, "--output-dir", output]
    result = cli(portable_checkout, "register", *args)
    assert result.returncode != 0 and "source volume changed" in result.stderr
    volume.write_bytes(original)
    (extracted / "D/D_67.csv").write_bytes(b"changed")
    result = cli(portable_checkout, "register", *args)
    assert result.returncode != 0 and "source member changed" in result.stderr
    assert not (output / "inputs").exists()
    assert not list(output.glob(".*staging*"))


def test_prepare_cli_rolls_back_partial_output_and_can_retry(portable_checkout, sources):
    data, audit, extracted, output = sources
    args = ["--data-root", data, "--source-audit-root", audit,
            "--extracted-root", extracted, "--output-dir", output]
    assert cli(portable_checkout, "register", *args).returncode == 0
    member = extracted / "D/D_67.csv"
    original = member.read_bytes()
    member.write_bytes(b"changed")
    result = cli(portable_checkout, "prepare", *args)
    assert result.returncode != 0 and "source member changed" in result.stderr
    assert not (output / "observations").exists()
    assert not list(output.glob(".*staging*"))
    member.write_bytes(original)
    assert cli(portable_checkout, "prepare", *args).returncode == 0


def test_prior_cli_is_callable_without_data_and_never_claims_source_read_or_solve(portable_checkout):
    root = portable_checkout
    args = ["--count", 32, "--seed", 7, "--max-proposals", 4096]
    result = cli(root, "prior", *args)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["prior_version"] == 1
    assert report["author_source_status"] == "registered_provenance_not_read_at_runtime"
    assert report["algebraic_initialization_solved"] is False
    assert report["simulation_started"] is False
    assert report["compute_budget"]["approved"] is False
    output = root / "results/SBI_0.1C/prior"
    samples = np.load(output / "candidates_11.npy")
    assert samples.shape == (32, 11)
    result = cli(root, "prior", *args)
    assert result.returncode != 0 and "refusing to overwrite" in result.stderr
    assert np.array_equal(samples, np.load(output / "candidates_11.npy"))


def test_prior_cli_budget_failure_leaves_no_half_published_run(portable_checkout):
    result = cli(portable_checkout, "prior", "--count", 64, "--seed", 0, "--max-proposals", 64)
    assert result.returncode != 0 and "proposal budget exhausted" in result.stderr
    output = portable_checkout / "results/SBI_0.1C"
    assert not (output / "prior").exists()
    assert not list(output.glob(".*staging*"))


def test_pilot_cli_has_no_mandatory_author_source_or_vito_weight_dependency(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("pilot_cli", ROOT / "scripts/run_sbi_0p1c_dfn_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((ROOT / "configs/internal/sbi_0p1c.json").read_text())
    config["prior"]["source_path"] = "scratch/absent/parameter_MJ1.py"
    monkeypatch.setattr(module, "load_config", lambda path: config)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic_test")
    monkeypatch.setenv("SLURMD_NODENAME", "c8")
    monkeypatch.setattr(sys, "argv", ["pilot", "--config", str(ROOT / "configs/internal/sbi_0p1c.json"),
                                    "--data-root", str(tmp_path / "no_data"),
                                    "--output-dir", str(tmp_path / "run")])
    calls = []

    def fake_run(config, pilot, output, metadata):
        calls.append(metadata)
        return {"status": "synthetic_no_forward"}

    monkeypatch.setattr(module, "run_pilot", fake_run)
    module.main()
    assert len(calls) == 1
    assert calls[0]["protected_1c_model_status"] == "absent_not_required"
    assert calls[0]["author_source_status"] == "registered_provenance_not_read_at_runtime"


def test_default_pilot_cli_cannot_reuse_historical_box_approval(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("pilot_budget_cli", ROOT / "scripts/run_sbi_0p1c_dfn_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", ["pilot", "--output-dir", str(tmp_path / "run")])
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic_test")
    monkeypatch.setenv("SLURMD_NODENAME", "c8")
    monkeypatch.setattr(module, "run_pilot", lambda *args, **kwargs: pytest.fail("historical budget reused"))
    with pytest.raises(ValueError, match="since pilot approval"):
        module.main()
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize("field,message", [("source_sha256", "code changed"),
                                           ("candidate_coordinates_sha256", "candidates changed")])
def test_pilot_cli_rejects_approved_code_or_candidate_drift_before_forward(tmp_path, monkeypatch, field, message):
    spec = importlib.util.spec_from_file_location("pilot_integrity_cli", ROOT / "scripts/run_sbi_0p1c_dfn_pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pilot = json.loads((ROOT / "configs/internal/sbi_0p1c_pilot.json").read_text())
    pilot[field] = {} if field == "source_sha256" else "0" * 64
    path = tmp_path / "pilot.json"
    path.write_text(json.dumps(pilot))
    monkeypatch.setattr(sys, "argv", ["pilot", "--config", str(ROOT / "configs/internal/sbi_0p1c.json"),
                                    "--pilot-config", str(path), "--data-root", str(tmp_path / "no_data"),
                                    "--output-dir", str(tmp_path / "run")])
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic_test")
    monkeypatch.setenv("SLURMD_NODENAME", "c8")
    monkeypatch.setattr(module, "run_pilot", lambda *args, **kwargs: pytest.fail("changed contract reached forward"))
    with pytest.raises(ValueError, match=message):
        module.main()
    assert not (tmp_path / "run").exists()


def test_real_explore_cli_uses_registered_observations_without_scratch_or_weights(portable_checkout, sources):
    data, audit, extracted, output = sources
    args = ["--data-root", data, "--source-audit-root", audit,
            "--extracted-root", extracted, "--output-dir", output]
    assert cli(portable_checkout, "register", *args).returncode == 0
    assert cli(portable_checkout, "prepare", *args).returncode == 0
    result = cli(portable_checkout, "explore", "--observation-root", data / "observations",
                 "--output-dir", output, "--count", 32, "--seed", 1, "--max-proposals", 4096)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["observed_curve_count"] == 2
    assert report["new_forward_count"] == 0 and report["prior_changed"] is False
    assert report["pool_count"] == 32
    assert (output / "regions/ranked_candidates.csv").exists()


def test_real_split_cli_has_no_prior_raw_source_or_old_weight_dependency(portable_checkout, real_observations):
    root = portable_checkout
    arguments = ["--observation-root", real_observations,
                 "--config", root / "absent_prior.json"]
    result = cli(root, "split", *arguments)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["cell_counts"] == {"development": 57, "validation": 12, "test": 12}
    assert report["encoded_counts"] == {"development": 284, "validation": 58, "test": 59}
    target = root / "results/SBI_0.1C/real_split"
    assert (target / "records.csv").is_file()
    original = (target / "manifest.json").read_bytes()
    result = cli(root, "split", *arguments)
    assert result.returncode != 0 and "refusing to overwrite" in result.stderr
    assert (target / "manifest.json").read_bytes() == original


def test_simulation_prepare_cli_freezes_candidates_without_solve_or_author_cache(portable_checkout):
    root = portable_checkout
    budget = json.loads((root / "configs/sbi_0p1c_simulation.json").read_text())
    budget.update(candidate_count=12, shard_size=4, max_proposals=4096)
    path = root / "configs/small_budget.json"
    path.write_text(json.dumps(budget))
    result = cli(root, "prepare-simulations", "--simulation-config", path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["candidate_count"] == 12 and report["simulation_started"] is False
    run = root / "results/SBI_0.1C/simulation"
    assert np.load(run / "candidates_11.npy").shape == (12, 11)
    assert not (run / "shards").exists()
    result = cli(root, "prepare-simulations", "--simulation-config", path)
    assert result.returncode != 0 and "refusing to overwrite" in result.stderr
    result = cli(root, "collect-simulations", "--run-root", run)
    assert result.returncode != 0 and "unfinished" in result.stderr
    assert not (run / "dataset").exists()


def test_simulation_collect_cli_requires_explicit_frozen_run(portable_checkout):
    result = cli(portable_checkout, "collect-simulations")
    assert result.returncode != 0 and "--run-root is required" in result.stderr


def test_train_posterior_cli_refuses_an_unauthorized_contract(portable_checkout):
    """The gate is what makes an accidental `sbatch` a no-op, and it has to hold on the CLI path.

    This hands the CLI an explicitly unauthorized copy rather than relying on the registered
    config's state: the registered contract has been authorized since the 2026-10-13 sign-off, so
    reading it here would have stopped testing the gate and started testing the calendar.
    """
    root = portable_checkout
    contract = json.loads((root / "configs/sbi_0p1c_posterior.json").read_text())
    contract.update(approved=False, training_allowed=False, authorization=None)
    path = root / "unauthorized_training.json"
    path.write_text(json.dumps(contract))
    result = cli(root, "train-posterior", "--training-config", path)
    assert result.returncode != 0
    assert "not authorized" in result.stderr
    assert not (root / "results/SBI_0.1C/training").exists()


def test_the_authorized_default_contract_still_publishes_nothing_without_its_dataset(portable_checkout):
    """The registered contract now passes the gate, so the CLI walks on to the frozen dataset --
    which a checkout without `results/` does not carry. It must still stop there, cleanly."""
    root = portable_checkout
    result = cli(root, "train-posterior")
    assert result.returncode != 0
    assert "not authorized" not in result.stderr
    assert "missing frozen dataset manifest" in result.stderr
    assert not (root / "results/SBI_0.1C/training").exists()


def test_evaluate_posterior_cli_requires_an_explicit_trained_run(portable_checkout):
    result = cli(portable_checkout, "evaluate-posterior")
    assert result.returncode != 0 and "--run-root is required" in result.stderr


def test_training_cli_exposes_only_recorded_short_runs_for_verification(portable_checkout):
    root = portable_checkout
    result = cli(root, "train-posterior", "--help")
    assert result.returncode == 0
    # argparse wraps help text, so compare against a whitespace-collapsed copy.
    help_text = " ".join(result.stdout.split())
    assert "--epochs EPOCHS" in help_text
    assert "--device DEVICE" in help_text
    assert help_text.count("short verification run only; recorded as a recipe deviation") == 2
    assert "--training-config TRAINING_CONFIG" in help_text


@pytest.mark.parametrize("job,partition", [("", "GPUcompute"), ("synthetic", "CPUcompute")])
def test_training_worker_cli_requires_real_gpu_slurm_context(tmp_path, job, partition):
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT}", SLURM_JOB_ID=job, SLURM_JOB_PARTITION=partition)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_sbi_0p1c_training.py"),
                            "--output-dir", str(tmp_path / "absent")],
                            env=env, text=True, capture_output=True)
    assert result.returncode != 0 and "requires Slurm on GPUcompute" in result.stderr


@pytest.mark.parametrize("job,partition", [("", "CPUcompute"), ("synthetic", "GPUcompute")])
def test_simulation_worker_cli_requires_real_cpu_slurm_context(tmp_path, job, partition):
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT}", SLURM_JOB_ID=job, SLURM_JOB_PARTITION=partition)
    result = subprocess.run([sys.executable, str(ROOT / "scripts/run_sbi_0p1c_simulation.py"),
                             "--run-root", str(tmp_path / "absent"), "--shard-id", "0"],
                            env=env, text=True, capture_output=True)
    assert result.returncode != 0 and "requires Slurm on CPUcompute" in result.stderr


def test_simulation_worker_passes_explicit_shard_and_runtime_to_engine(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("simulation_worker_cli", ROOT / "scripts/run_sbi_0p1c_simulation.py")
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "CPUcompute")
    monkeypatch.setenv("SLURMD_NODENAME", "synthetic_node")
    monkeypatch.setattr(sys, "argv", ["worker", "--run-root", str(tmp_path), "--shard-id", "7"])
    calls = []
    def fake(root, shard, runtime):
        calls.append((root, shard, runtime))
        return {"status": "completed_shard"}
    monkeypatch.setattr(module, "run_shard", fake)
    module.main()
    assert len(calls) == 1 and calls[0][0] == tmp_path and calls[0][1] == 7
    assert calls[0][2]["partition"] == "CPUcompute" and calls[0][2]["slurm_job_id"] == "synthetic"
