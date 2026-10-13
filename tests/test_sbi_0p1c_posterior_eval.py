import json
from pathlib import Path

import pytest

from calibration.sbi_0p1c_posterior_eval import (DIMENSION_NAMES, SBC_BINS, evaluate_posterior, verify_training_run)
from test_sbi_0p1c_training import ROOT, digest, dataset, tiny_training_config

CONFIG = ROOT / "configs/sbi_0p1c_physical_prior.json"


def trained_run(tmp_path, dataset, *, epochs=1):
    config = tiny_training_config(tmp_path, dataset)
    from calibration.sbi_0p1c_training import train_posterior

    train_posterior(CONFIG, config, tmp_path / "out", device="cpu", epochs=epochs)
    return tmp_path / "out/training", config


def evaluate(tmp_path, run, config, **kwargs):
    return evaluate_posterior(CONFIG, config, run, tmp_path / "evaluation",
                              **{"device": "cpu", "num_samples": 16, "max_points": 2, **kwargs})


def test_evaluation_publishes_per_dimension_descriptions_and_never_a_verdict(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    report = evaluate(tmp_path, run, config)
    metrics = report["metrics"]
    assert report["dimension_names"] == list(DIMENSION_NAMES)
    for key in ("posterior_mean_rmse", "posterior_mean_bias", "posterior_std_mean", "prior_std_over_points",
                "contraction", "sbc_chi2"):
        assert len(metrics[key]) == 11, key
    assert set(metrics) == {"posterior_mean_bias", "posterior_mean_rmse", "posterior_std_mean",
                            "prior_std_over_points", "contraction", "coverage", "sbc_rank_histogram",
                            "sbc_chi2", "sample_count"}
    assert set(metrics["coverage"]) == {"0.5", "0.8", "0.9", "0.95"}
    assert all(len(values) == 11 for values in metrics["coverage"].values())
    assert len(metrics["sbc_rank_histogram"]) == SBC_BINS
    assert all(len(row) == 11 for row in metrics["sbc_rank_histogram"])
    assert report["annotations"]["verdict_emitted"] is False
    assert report["interpretation"].startswith("Per-dimension descriptive values")
    assert report["evaluation_point_count"] == 2 and report["holdout_point_count"] == 3
    assert report["evaluation_points_are_subset"] is True
    assert "tarp" in report["unsupported"]


def test_evaluation_annotations_are_derived_from_the_reported_values(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    report = evaluate(tmp_path, run, config)
    metrics, annotations = report["metrics"], report["annotations"]
    threshold = annotations["contraction_flag_threshold"]
    expected = [DIMENSION_NAMES[dim] for dim, value in enumerate(metrics["contraction"]) if value < threshold]
    assert annotations["contraction_below_threshold"] == expected
    expected_sbc = [DIMENSION_NAMES[dim] for dim, value in enumerate(metrics["sbc_chi2"])
                    if value > annotations["sbc_critical_95_dof9"]]
    assert annotations["sbc_chi2_above_95pct_critical"] == expected_sbc
    assert annotations["leakage_above_threshold"] == (report["region_leakage_fraction"] >
                                                      annotations["leakage_flag_threshold"])
    assert report["region_leakage_fraction"] >= 0


def test_evaluation_uses_the_whole_holdout_when_no_cost_cap_is_given(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    report = evaluate(tmp_path, run, config, max_points=None)
    assert report["evaluation_point_count"] == 3 and report["evaluation_points_are_subset"] is False
    assert report["subset_selection"] == "uniform without replacement, seeded"


def test_evaluation_publishes_an_indexed_directory_and_refuses_to_overwrite(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    report = evaluate(tmp_path, run, config)
    directory = tmp_path / "evaluation/posterior_evaluation"
    assert report["files_sha256"] == {name: digest(directory / name) for name in report["files_sha256"]}
    assert (directory / "per_dimension.csv").read_text().splitlines()[0].startswith("dimension,")
    assert len((directory / "per_dimension.csv").read_text().splitlines()) == 12
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        evaluate(tmp_path, run, config)


def test_evaluation_refuses_a_tampered_estimator(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    with open(run / "estimator.pt", "ab") as handle:
        handle.write(b"\x00")
    with pytest.raises(ValueError, match="trained artifact changed"):
        evaluate(tmp_path, run, config)


def test_evaluation_refuses_a_run_whose_inference_source_has_moved_on(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["source_sha256"]["src/calibration/sbi_0p1c_posterior.py"] = "0" * 64
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inference source changed"):
        verify_training_run(run)


DRIFTED = "src/calibration/sbi_0p1c_posterior.py"


def drifted_run(tmp_path, dataset, *names):
    """A run whose manifest claims a different hash for each named inference source file.

    This is what job 38056 looks like from the evaluator's side after the device fix:
    the weights are real and the artifact hashes are intact, but the recorded source
    hash no longer describes the working tree.
    """
    run, config = trained_run(tmp_path, dataset)
    manifest = json.loads((run / "manifest.json").read_text())
    for name in names or (DRIFTED,):
        manifest["source_sha256"][name] = "0" * 64
    (run / "manifest.json").write_text(json.dumps(manifest))
    return run, config


def test_a_named_source_drift_is_accepted_and_recorded(tmp_path, dataset):
    """Acceptance is per file and carries a rationale; a blank acceptance is not a bypass."""
    run, _ = drifted_run(tmp_path, dataset)
    manifest, _, record = verify_training_run(run, accepted_source_drift={DRIFTED: "device placement only"})
    # The manifest's own claim is untouched: we record what the run published, we do not rewrite it.
    assert manifest["source_sha256"][DRIFTED] == "0" * 64
    entry = record["accepted_source_drift"][DRIFTED]
    assert entry["recorded_sha256"] == "0" * 64
    assert entry["found_sha256"] == digest(ROOT / DRIFTED)
    assert entry["rationale"] == "device placement only"


def test_an_acceptance_that_did_not_drift_is_refused(tmp_path, dataset):
    """Otherwise stale acceptances pile up and quietly widen what the next evaluation tolerates."""
    run, _ = trained_run(tmp_path, dataset)
    with pytest.raises(ValueError, match="did not drift"):
        verify_training_run(run, accepted_source_drift={DRIFTED: "copied from a previous run"})


def test_an_empty_rationale_is_refused(tmp_path, dataset):
    run, _ = drifted_run(tmp_path, dataset)
    with pytest.raises(ValueError, match="rationale"):
        verify_training_run(run, accepted_source_drift={DRIFTED: "   "})


def test_drift_in_a_file_that_was_not_named_is_still_refused(tmp_path, dataset):
    """An acceptance covers the file it names and nothing else."""
    run, _ = drifted_run(tmp_path, dataset, DRIFTED, "src/calibration/sbi_0p1c_prior.py")
    with pytest.raises(ValueError, match="inference source changed since training: src/calibration/sbi_0p1c_prior.py"):
        verify_training_run(run, accepted_source_drift={DRIFTED: "device placement only"})


def test_evaluation_records_the_accepted_drift_in_the_report(tmp_path, dataset):
    run, config = drifted_run(tmp_path, dataset)
    report = evaluate(tmp_path, run, config, accepted_source_drift={DRIFTED: "device placement only"})
    entry = report["source_verification"]["accepted_source_drift"][DRIFTED]
    assert entry["recorded_sha256"] == "0" * 64 and entry["rationale"] == "device placement only"
    assert report["source_verification"]["enforce_source"] is True


def test_evaluation_refuses_a_drift_it_was_not_told_about(tmp_path, dataset):
    run, config = drifted_run(tmp_path, dataset)
    with pytest.raises(ValueError, match="inference source changed"):
        evaluate(tmp_path, run, config)


def test_evaluation_refuses_an_incomplete_training_run(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    (run / "training_report.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        verify_training_run(run)


def test_evaluation_never_writes_into_the_training_run(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    before = sorted(path.name for path in run.iterdir())
    evaluate(tmp_path, run, config)
    assert sorted(path.name for path in run.iterdir()) == before


def test_registered_validation_block_declares_what_is_and_is_not_computed():
    registered = json.loads((ROOT / "configs/sbi_0p1c_training.json").read_text())
    validation = registered["validation"]
    assert validation["run_tarp"] is False and "run_tarp_note" in validation
    assert validation["num_samples"] == 1000
    # 4975 is the frozen holdout's size, so the cap no longer drops any of it. The 2026-10-13
    # sign-off asked for a whole-holdout evaluation, and the note that said to do so is gone
    # rather than left standing as an instruction the config contradicts.
    assert validation["max_evaluation_points"] == 4975
    assert "Raise it" not in validation["max_evaluation_points_note"]
    assert validation["seed"] != registered["training"]["seed"]
    assert "calibration guarantee" in validation["note"]
    assert "tarp" in registered["validation"]["run_tarp_note"].lower()


def test_evaluation_refuses_a_base_config_the_run_did_not_train_under(tmp_path, dataset):
    """The base config is what defines the physical region the posterior is masked to. A run and
    an evaluation that disagree about it are two different experiments sharing one manifest."""
    run, config = trained_run(tmp_path, dataset)
    stranger = tmp_path / "stranger_base.json"
    stranger.write_text(CONFIG.read_text() + "\n")
    with pytest.raises(ValueError, match="different base config"):
        evaluate_posterior(stranger, config, run, tmp_path / "evaluation",
                           device="cpu", num_samples=16, max_points=2)


def test_evaluation_refuses_a_training_config_the_run_did_not_publish(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    edited = json.loads(config.read_text())
    edited["validation"]["max_evaluation_points"] = 4
    stranger = tmp_path / "stranger_training.json"
    stranger.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="different training config"):
        evaluate(tmp_path, run, stranger)


def test_verify_training_run_checks_the_configs_it_is_handed(tmp_path, dataset):
    run, config = trained_run(tmp_path, dataset)
    verify_training_run(run, config_path=CONFIG, training_config_path=config)
    with pytest.raises(ValueError, match="different training config"):
        verify_training_run(run, config_path=CONFIG, training_config_path=CONFIG)
