"""One real RPT Q-V identified to 11D, then forwarded and overlaid; no truth exists."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.sbi_0p1c_observation import sha256
from calibration.sbi_0p1c_prior import domain_diagnostics, sample_prior
from calibration.sbi_0p1c_real_identification import (
    FORWARD_LABELS, SPREAD_DIMENSION, identify, identify_real_observation, load_config, posterior_sampler,
    overlap_report, run_forwards, select_observation)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/internal/sbi_0p1c_real_identification.json"
BASE = json.loads((ROOT / "configs/sbi_0p1c_prior.json").read_text())


def written(path, payload):
    path.write_text(json.dumps(payload))
    return path


def identification_config(tmp_path, *, identification=None, **changes):
    config = json.loads(CONFIG.read_text())
    if identification:
        config["identification"] = {**config["identification"], **identification}
    return written(tmp_path / "identify.json", {**config, **changes})


def split_config(tmp_path):
    return written(tmp_path / "split.json", {
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "cell_counts": {"development": 57, "validation": 12, "test": 12},
        "cell_ids": {"development": list(range(1, 58)), "validation": list(range(58, 70)),
                     "test": list(range(70, 82))}})


def observation_root(tmp_path, cells=(1, 2, 3), cycles=(100,)):
    """A minimal registered observation store with the frozen (100,2) float32 encoding."""
    root = tmp_path / "observations"
    rows = ["cell_id,nominal_checkpoint_cycles,source_member,status,quality_notes,report"]
    for cell in cells:
        for cycle in cycles:
            directory = root / f"cell_{cell}" / f"rpt_{cycle}"
            directory.mkdir(parents=True)
            q = np.linspace(0.0, 3.1, 100)
            v = 3.6 - 1.0 * (q / q[-1]) ** 2
            np.save(directory / "observation_qv.npy",
                    np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32))
            written(directory / "report.json", {
                "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted", "cell_id": cell,
                "nominal_checkpoint_cycles": cycle, "status": "encoded_not_inferred",
                "source_member": f"D/D_{cell}.csv",
                "observation_shape": [100, 2], "observation_dtype": "float32",
                "observation_sha256": sha256(directory / "observation_qv.npy")})
            rows.append(f"{cell},{cycle},D/D_{cell}.csv,encoded_not_inferred,[]"
                        f",cell_{cell}/rpt_{cycle}/report.json")
    (root / "records.csv").write_text("\n".join(rows) + "\n")
    written(root / "manifest.json", {"experiment": "SBI_0.1C", "dataset_role": "Joule-adapted"})
    return root


def curve(tmp_path, offset=0.0):
    q = np.linspace(0.0, 3.1, 100)
    v = 3.6 - 1.0 * (q / q[-1]) ** 2 + offset
    return np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32)


def in_domain_draws(count=64, seed=5):
    """A tight cloud around one region-valid coordinate, so the mean is valid too."""
    base = sample_prior(BASE, 1, seed=seed, max_proposals=8192)[0][0]
    cloud = base + np.random.default_rng(seed).normal(0.0, 1e-6, (count, 11))
    assert domain_diagnostics(cloud, BASE)["valid"].all()
    return cloud


def fake_forward(coordinates, config, pilot):
    values = np.asarray(coordinates, dtype=float)
    q = np.linspace(0.0, 3.1, 100)
    v = 3.6 - 1.0 * (q / q[-1]) ** 2 + 0.05 * values[SPREAD_DIMENSION]
    return {"trace": pd.DataFrame({"time_s": np.arange(100) * 2.0, "capacity_ah": q, "voltage_v": v,
                                   "current_a": np.full(100, -0.35)}),
            "observation": np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32),
            "diagnostics": {"terminations": ["event: voltage", "event: current"]}}


def test_config_requires_an_explicit_non_training_approval(tmp_path):
    loaded = load_config(CONFIG)
    assert loaded["experiment"] == "SBI_0.1C" and loaded["approved"] is True
    assert loaded["protocol"]["mode"] == "CC-CV" and loaded["prior"]["kind"]
    for change, message in (("approved", "approv"), ("training_allowed", "train"),
                            ("replace_failed_candidates", "replace")):
        flipped = {"approved": False, "training_allowed": True, "replace_failed_candidates": True}[change]
        with pytest.raises(ValueError, match=message):
            load_config(identification_config(tmp_path, **{change: flipped}))


def test_config_refuses_a_budget_that_names_a_different_base_contract(tmp_path):
    with pytest.raises(ValueError, match="base"):
        load_config(identification_config(tmp_path, base_config_sha256="0" * 64))


def test_config_keeps_the_frozen_solver_and_protocol_of_the_fixed_model(tmp_path):
    pilot = json.loads((ROOT / "configs/internal/sbi_0p1c_physical_pilot.json").read_text())
    config = load_config(CONFIG)
    assert config["solver"] == pilot["solver"]
    assert config["output_period_s"] == pilot["output_period_s"]


@pytest.mark.parametrize("change", [
    {"solver": {"class": "ModifiedSolver"}},
    {"output_period_s": 1},
])
def test_config_refuses_solver_contract_overrides(tmp_path, change):
    with pytest.raises(ValueError, match="physical-pilot"):
        load_config(identification_config(tmp_path, **change))


def test_selection_takes_the_lowest_development_cell_and_never_reads_the_curve(tmp_path):
    root = observation_root(tmp_path, cells=(3, 1, 2))
    chosen = select_observation(load_config(CONFIG), root, split_config(tmp_path))
    assert chosen["cell_id"] == 1
    assert chosen["piece"] == "development"
    assert chosen["nominal_checkpoint_cycles"] == 100
    assert chosen["observation"].shape == (100, 2) and chosen["observation"].dtype == np.float32
    assert chosen["source_member"] == "D/D_1.csv"
    assert chosen["observation_sha256"] == sha256(root / "cell_1/rpt_100/observation_qv.npy")


def test_selection_refuses_a_derived_cell_that_is_not_the_frozen_expectation(tmp_path):
    root = observation_root(tmp_path, cells=(1, 2))
    config = identification_config(tmp_path, identification={"expected_cell_id": 2})
    with pytest.raises(ValueError, match="expected_cell_id"):
        select_observation(load_config(config), root, split_config(tmp_path))


def test_selection_refuses_a_cell_that_the_split_holds_out(tmp_path):
    root = observation_root(tmp_path, cells=(58,))
    config = identification_config(tmp_path, identification={"expected_cell_id": 58, "piece": "development"})
    with pytest.raises(ValueError, match="development"):
        select_observation(load_config(config), root, split_config(tmp_path))


def test_selection_refuses_observation_bytes_that_changed(tmp_path):
    root = observation_root(tmp_path, cells=(1,))
    path = root / "cell_1/rpt_100/observation_qv.npy"
    changed = np.load(path)
    changed[0, 1] += 0.01
    np.save(path, changed)
    with pytest.raises(ValueError, match="sha256"):
        select_observation(load_config(CONFIG), root, split_config(tmp_path))


def test_selection_refuses_a_curve_that_is_not_the_frozen_encoding(tmp_path):
    root = observation_root(tmp_path, cells=(1,))
    path = root / "cell_1/rpt_100/observation_qv.npy"
    np.save(path, np.load(path).astype(np.float64))
    report = root / "cell_1/rpt_100/report.json"
    written(report, {**json.loads(report.read_text()), "observation_sha256": sha256(path)})
    with pytest.raises(ValueError, match="float32"):
        select_observation(load_config(CONFIG), root, split_config(tmp_path))


def test_identification_keeps_the_draws_and_takes_their_mean_as_the_first_forward(tmp_path):
    draws = in_domain_draws()
    identified = identify(curve(tmp_path), load_config(CONFIG), sampler=lambda observation: draws)
    assert identified["draws"].shape == (64, 11)
    assert len(identified["candidate_coordinates"]) == len(FORWARD_LABELS) == 3
    np.testing.assert_allclose(identified["candidate_coordinates"][0], draws.mean(axis=0))
    assert all(any(np.array_equal(row, draw) for draw in draws)
               for row in identified["candidate_coordinates"][1:])
    assert domain_diagnostics(identified["candidate_coordinates"], BASE)["valid"].all()


def test_the_two_spread_forwards_sit_at_the_extremes_of_the_identified_dimension(tmp_path):
    draws = in_domain_draws()
    identified = identify(curve(tmp_path), load_config(CONFIG), sampler=lambda observation: draws)
    low, high = identified["candidate_coordinates"][1:]
    assert low[SPREAD_DIMENSION] < high[SPREAD_DIMENSION]
    assert low[SPREAD_DIMENSION] <= np.quantile(draws[:, SPREAD_DIMENSION], 0.5)
    assert high[SPREAD_DIMENSION] >= np.quantile(draws[:, SPREAD_DIMENSION], 0.5)
    assert np.isclose(low[SPREAD_DIMENSION], np.quantile(draws[:, SPREAD_DIMENSION], 0.1), atol=1e-6) or \
        np.isclose(high[SPREAD_DIMENSION], np.quantile(draws[:, SPREAD_DIMENSION], 0.9), atol=1e-6)
    assert set(identified["labels"]) == set(FORWARD_LABELS)


def test_identification_refuses_draws_that_are_not_region_valid(tmp_path):
    draws = in_domain_draws()
    draws[0, 7] = 0.99
    with pytest.raises(ValueError, match="region"):
        identify(curve(tmp_path), load_config(CONFIG), sampler=lambda observation: draws)


def test_identification_refuses_a_posterior_mean_that_leaves_the_region(tmp_path, monkeypatch):
    import calibration.sbi_0p1c_real_identification as module

    draws, real = in_domain_draws(), domain_diagnostics

    def mean_is_outside(values, config):
        result = real(values, config)
        if np.allclose(values, draws.mean(axis=0)[None, :]):
            return {**result, "valid": np.zeros(len(values), dtype=bool)}
        return result

    monkeypatch.setattr(module, "domain_diagnostics", mean_is_outside)
    with pytest.raises(ValueError, match="mean"):
        identify(curve(tmp_path), load_config(CONFIG), sampler=lambda observation: draws)


def test_identification_refuses_a_sampler_that_returns_the_wrong_shape(tmp_path):
    with pytest.raises(ValueError, match="11"):
        identify(curve(tmp_path), load_config(CONFIG), sampler=lambda observation: np.zeros((4, 7)))


def test_every_forward_runs_under_the_registered_solver_and_protocol(tmp_path):
    seen = []
    config = load_config(CONFIG)
    coordinates = in_domain_draws(count=3)[:3]

    def runner(values, contract, pilot):
        seen.append((np.array(values), dict(pilot["solver"]), pilot["output_period_s"]))
        return fake_forward(values, contract, pilot)

    results = run_forwards(coordinates, config, runner=runner)
    assert len(results) == 3
    assert [solver for _, solver, _ in seen] == [config["solver"]] * 3
    assert [period for _, _, period in seen] == [config["output_period_s"]] * 3
    for passed, expected in zip((values for values, _, _ in seen), coordinates):
        np.testing.assert_allclose(passed, expected)


def test_overlap_reports_the_capacity_and_voltage_gaps_of_each_forward(tmp_path):
    config = load_config(CONFIG)
    measured = curve(tmp_path)
    coordinates = in_domain_draws(count=3)[:3]
    results = run_forwards(coordinates, config, runner=fake_forward)
    summary = overlap_report(measured, results, config)
    assert set(summary) == set(FORWARD_LABELS)
    for label, entry in summary.items():
        assert set(entry) >= {"measured_capacity_ah", "simulated_capacity_ah", "capacity_delta_ah",
                              "initial_voltage_delta_v", "voltage_rmse_v", "common_capacity_point_fraction",
                              "start_voltage_residual_v", "remaining_common_voltage_rmse_v"}
        assert entry["common_capacity_point_fraction"] > 0


def test_publication_writes_the_overlay_and_refuses_to_overwrite(tmp_path):
    root, output = observation_root(tmp_path, cells=(1,)), tmp_path / "results"
    draws = in_domain_draws()
    report = identify_real_observation(
        CONFIG, split_config(tmp_path), root, tmp_path / "run", output,
        sampler=lambda observation: draws, runner=fake_forward)
    target = Path(report["output_directory"])
    assert target == output / "real_identification"
    for name in ("identification_report.json", "posterior_draws.npy", "overlay.png", "forwards.npz",
                 "manifest.json"):
        assert (target / name).is_file(), name
    assert report["real_cells_used"] is True
    assert report["parameter_truth_available"] is False
    assert report["annotations"]["verdict_emitted"] is False
    assert report["cell_id"] == 1 and report["nominal_checkpoint_cycles"] == 100
    assert json.loads((target / "manifest.json").read_text())["files_sha256"]
    with pytest.raises(FileExistsError):
        identify_real_observation(
            CONFIG, split_config(tmp_path), root, tmp_path / "run", output,
            sampler=lambda observation: draws, runner=fake_forward)


def test_source_validation_failure_does_not_publish_identification(tmp_path):
    root, output = observation_root(tmp_path, cells=(1,)), tmp_path / "results"

    def reject_publication():
        raise RuntimeError("inference source changed during the run")

    with pytest.raises(RuntimeError, match="source changed"):
        identify_real_observation(
            CONFIG, split_config(tmp_path), root, tmp_path / "run", output,
            sampler=lambda observation: in_domain_draws(), runner=fake_forward,
            before_publish=reject_publication)
    assert not (output / "real_identification").exists()


def test_registered_seed_reproduces_posterior_draws(tmp_path, monkeypatch):
    import torch
    import calibration.sbi_0p1c_posterior as posterior_module

    class RandomPosterior:
        @classmethod
        def load(cls, *args, **kwargs):
            return cls()

        def sample(self, shape, *, x):
            return torch.rand((*shape, 11))

    monkeypatch.setattr(posterior_module, "Sbi0p1cPosterior", RandomPosterior)
    config = load_config(CONFIG)
    first = posterior_sampler(config, tmp_path)(curve(tmp_path))
    second = posterior_sampler(config, tmp_path)(curve(tmp_path))
    np.testing.assert_array_equal(first, second)


def test_the_published_draws_are_the_ones_the_forwards_used(tmp_path):
    root, output = observation_root(tmp_path, cells=(1,)), tmp_path / "results"
    draws = in_domain_draws()
    report = identify_real_observation(
        CONFIG, split_config(tmp_path), root, tmp_path / "run", output,
        sampler=lambda observation: draws, runner=fake_forward)
    stored = np.load(Path(report["output_directory"]) / "posterior_draws.npy")
    np.testing.assert_allclose(stored, draws)
    assert report["identification"]["sample_count"] == len(draws)
