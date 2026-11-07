"""Gated CLI for the fixed-summary GP/MCMC identification."""

import json
from pathlib import Path

import numpy as np

from calibration.joule_mj1_7d_gp import load_prior, prior_bounds
from calibration.joule_mj1_7d_summary import summarize, summarize_single_rpt
from scripts.joule_mj1_7d_identify import main


CONFIG = Path(__file__).resolve().parents[1] / "configs/internal/joule_mj1_7d_identification.json"


def _dataset(root: Path, n: int = 40, seed: int = 1):
    rng = np.random.default_rng(seed)
    low, high = prior_bounds(load_prior())
    theta = rng.uniform(low, high, size=(n, 7))
    difference = rng.normal(scale=0.01, size=(n, 488))
    ids = np.arange(n)
    root.mkdir(parents=True)
    np.save(root / "candidate_ids.npy", ids)
    np.save(root / "theta_log10.npy", theta)
    np.save(root / "predicted_difference_488.npy", difference)
    np.save(root / "train_candidate_ids.npy", ids[:32])
    np.save(root / "validation_candidate_ids.npy", ids[32:])
    return summarize(difference[0])[0]


def _config(tmp_path: Path, *, approved: bool):
    contract = json.loads(CONFIG.read_text(encoding="utf-8"))
    contract["execution_approved"] = approved
    contract["authorization"] = "test-fixture-only" if approved else None
    contract["gp"]["restarts"] = 0
    contract["mcmc"].update({"steps": 600, "burn_in": 200, "thin": 2, "proposal_scale": 0.1})
    path = tmp_path / "identification_config.json"
    path.write_text(json.dumps(contract), encoding="utf-8")
    return path


def test_unapproved_cli_exits_two_without_output(tmp_path):
    dataset = tmp_path / "dataset"
    observed = _dataset(dataset)
    np.save(tmp_path / "observed.npy", observed)
    output = tmp_path / "out"
    code = main([
        "--config", str(_config(tmp_path, approved=False)),
        "--frozen-dataset", str(dataset),
        "--observed-summary", str(tmp_path / "observed.npy"),
        "--output-dir", str(output),
        "--execute",
    ])
    assert code == 2
    assert not output.exists()


def test_approved_cli_writes_bounded_posterior_and_refuses_overwrite(tmp_path):
    dataset = tmp_path / "dataset"
    observed = _dataset(dataset)
    np.save(tmp_path / "observed.npy", observed)
    output = tmp_path / "out"
    arguments = [
        "--config", str(_config(tmp_path, approved=True)),
        "--frozen-dataset", str(dataset),
        "--observed-summary", str(tmp_path / "observed.npy"),
        "--output-dir", str(output),
        "--execute",
    ]
    assert main(arguments) == 0
    samples = np.load(output / "posterior_samples_log10.npy")
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert samples.ndim == 2 and samples.shape[1] == 7
    assert np.isfinite(samples).all()
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert summary["scientific_acceptance"] is False
    assert summary["likelihood_approximation"] == "diagonal_gp_plus_working_error"
    assert main(arguments) == 2


def test_single_rpt_cli_uses_the_registered_subset(tmp_path):
    dataset = tmp_path / "dataset"
    observed_19 = _dataset(dataset)
    difference = np.load(dataset / "predicted_difference_488.npy")[0]
    observed, _ = summarize_single_rpt(difference, rpt_cycle=400)
    np.save(tmp_path / "observed.npy", observed)
    output = tmp_path / "out"
    code = main([
        "--config", str(_config(tmp_path, approved=True)),
        "--frozen-dataset", str(dataset),
        "--observed-summary", str(tmp_path / "observed.npy"),
        "--rpt-cycle", "400",
        "--output-dir", str(output),
        "--execute",
    ])
    assert code == 0
    payload = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert payload["rpt_cycle"] == 400
    assert payload["summary_dimension"] == 11
    assert "rpt_capacity_400" in payload["summary_features"]
    assert "rpt_capacity_200" not in payload["summary_features"]
