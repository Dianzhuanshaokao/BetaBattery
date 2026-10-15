"""Every encoded RPT curve closed through the posterior and summarized; no truth exists."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calibration.sbi_0p1c_closed_loop import (
    FORWARD_LABELS, PIECES, SPREAD_DIMENSION, aggregate, baseline_coordinates, curve_metrics,
    enumerate_observations, headline, load_config, metric_rows, protocol_of, run_closed_loop,
    run_solves, sample_curves, select_forward_coordinates)
from calibration.sbi_0p1c_observation import sha256
from calibration.sbi_0p1c_prior import domain_diagnostics, sample_prior

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/sbi_0p1c_closed_loop.json"
BASE = json.loads((ROOT / "configs/sbi_0p1c_physical_prior.json").read_text())
CHECKPOINTS = (100, 200, 300, 400, 500)
ENCODED = {(1, 100): "D", (1, 200): "DM", (58, 100): "D", (70, 100): "D"}


def written(path, payload):
    path.write_text(json.dumps(payload))
    return path


def closed_loop_config(tmp_path, **changes):
    config = json.loads(CONFIG.read_text())
    return written(tmp_path / "loop.json", {**config, **changes})


def split_config(tmp_path):
    return written(tmp_path / "split.json", {
        "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted",
        "cell_counts": {"development": 57, "validation": 12, "test": 12},
        "cell_ids": {"development": list(range(1, 58)), "validation": list(range(58, 70)),
                     "test": list(range(70, 82))}})


def curve(cell, cycle, *, offset=0.0):
    q = np.linspace(0.0, 3.1, 100)
    v = 3.6 - 1.0 * (q / q[-1]) ** 2 + offset + 0.001 * cell + 0.0001 * cycle
    return np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32)


def observation_root(tmp_path):
    """A full 405-row registry; only the ENCODED four carry an encoded observation."""
    root = tmp_path / "observations"
    rows = []
    for cycle in CHECKPOINTS:
        for cell in range(1, 82):
            encoded = ENCODED.get((cell, cycle))
            prefix = encoded or ("D" * CHECKPOINTS.index(cycle) or "D")
            member = f"{prefix}/{prefix}_{cell}.csv"
            report = Path(f"cell_{cell}") / f"rpt_{cycle}" / "report.json"
            if encoded is None:
                rows.append({"cell_id": cell, "nominal_checkpoint_cycles": cycle, "source_member": member,
                             "status": "source_curve_not_encodable", "quality_notes": "[]",
                             "report": report.as_posix()})
                continue
            directory = root / f"cell_{cell}" / f"rpt_{cycle}"
            directory.mkdir(parents=True)
            np.save(directory / "observation_qv.npy", curve(cell, cycle))
            written(directory / "report.json", {
                "experiment": "SBI_0.1C", "dataset_role": "Joule-adapted", "cell_id": cell,
                "nominal_checkpoint_cycles": cycle, "status": "encoded_not_inferred",
                "source_member": member, "observation_shape": [100, 2], "observation_dtype": "float32",
                "observation_sha256": sha256(directory / "observation_qv.npy")})
            rows.append({"cell_id": cell, "nominal_checkpoint_cycles": cycle, "source_member": member,
                         "status": "encoded_not_inferred", "quality_notes": "[]",
                         "report": report.as_posix()})
    root.mkdir(parents=True, exist_ok=True)
    with (root / "records.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["nominal_checkpoint_cycles"], -item["cell_id"])):
            writer.writerow(row)
    written(root / "manifest.json", {"experiment": "SBI_0.1C", "dataset_role": "Joule-adapted"})
    return root


_BASE_COORDINATE = []


def base_coordinate(config):
    if not _BASE_COORDINATE:
        _BASE_COORDINATE.append(sample_prior(config, 1, seed=11, max_proposals=8192)[0][0])
    return _BASE_COORDINATE[0]


def in_domain_draws(config, count=64, shift=0.0, seed=5):
    """A tight cloud around one region-valid coordinate, so the mean is valid too."""
    cloud = base_coordinate(config) + np.random.default_rng(seed).normal(0.0, 1e-6, (count, 11))
    cloud[:, SPREAD_DIMENSION] += shift
    assert domain_diagnostics(cloud, config)["valid"].all()
    return cloud


class StubPosterior:
    """Draws keyed by the observation bytes, with optional batch stalls and one broken curve."""

    def __init__(self, config, observations, count=None, *, stall_batches=False, broken_index=None):
        self.count = int(count or config["identification"]["num_samples"])
        count = self.count
        self.stall_batches = stall_batches
        curves = [entry["observation"] if isinstance(entry, dict) else entry for entry in observations]
        self.broken = None if broken_index is None else curves[broken_index].tobytes()
        self.draws = {observation.tobytes(): in_domain_draws(config, count, shift=index * 1e-5,
                                                             seed=100 + index)
                      for index, observation in enumerate(curves)}

    def sample_batched(self, sample_shape, x, **kwargs):
        rows = np.asarray(x, dtype=np.float32).reshape(-1, 200)
        if rows.shape[0] > 1 and self.stall_batches:
            raise RuntimeError("batched sampling stalled across conditions")
        columns = []
        for row in rows:
            key = row.astype(np.float32).tobytes()
            if self.broken is not None and key == self.broken:
                raise RuntimeError("no region-valid draw for this observation")
            columns.append(self.draws[key][: int(sample_shape[0])])
        return np.stack(columns, axis=1)


def fake_forward(coordinates, config, pilot):
    values = np.asarray(coordinates, dtype=float)
    q = np.linspace(0.0, 3.1, 100)
    v = 3.6 - 1.0 * (q / q[-1]) ** 2 + 0.02 * values[SPREAD_DIMENSION]
    return {"trace": pd.DataFrame({"time_s": np.arange(100) * 2.0, "capacity_ah": q, "voltage_v": v,
                                   "current_a": np.full(100, -0.35)}),
            "observation": np.column_stack((q / 3.5, (v - 2.5) / 1.7)).astype(np.float32),
            "diagnostics": {"terminations": ["event: voltage", "event: current"],
                            "cv_duration_s": 10.0, "endpoint_capacity_ah": 3.1, "duration_s": 33000.0}}


def failing_forward(coordinates, config, pilot):
    raise RuntimeError("DFN did not reach a named termination")


def store_and_split(tmp_path):
    root, split = observation_root(tmp_path), split_config(tmp_path)
    return root, split, enumerate_observations(root, split)["observations"]


def test_config_requires_an_explicit_non_training_approval(tmp_path):
    loaded = load_config(CONFIG)
    assert loaded["experiment"] == "SBI_0.1C" and loaded["approved"] is True
    assert loaded["protocol"]["mode"] == "CC-CV" and loaded["prior"]["kind"]
    for change, message in (("approved", "approv"), ("training_allowed", "train"),
                            ("replace_failed_candidates", "replace")):
        flipped = {"approved": False, "training_allowed": True, "replace_failed_candidates": True}[change]
        with pytest.raises(ValueError, match=message):
            load_config(closed_loop_config(tmp_path, **{change: flipped}))


def test_config_refuses_a_budget_that_names_a_different_base_contract(tmp_path):
    with pytest.raises(ValueError, match="base"):
        load_config(closed_loop_config(tmp_path, base_config_sha256="0" * 64))


def test_config_keeps_the_frozen_solver_and_protocol_of_the_fixed_model(tmp_path):
    pilot = json.loads((ROOT / "configs/sbi_0p1c_physical_pilot.json").read_text())
    config = load_config(CONFIG)
    assert config["solver"] == pilot["solver"]
    assert config["output_period_s"] == pilot["output_period_s"]


@pytest.mark.parametrize("change", [
    {"solver": {"class": "ModifiedSolver"}},
    {"output_period_s": 1},
])
def test_config_refuses_solver_contract_overrides(tmp_path, change):
    with pytest.raises(ValueError, match="physical-pilot"):
        load_config(closed_loop_config(tmp_path, **change))


def test_config_refuses_a_scope_that_is_not_every_encoded_record(tmp_path):
    config = json.loads(CONFIG.read_text())
    config["identification"] = {**config["identification"], "piece": "development"}
    with pytest.raises(ValueError, match="every encoded record"):
        load_config(written(tmp_path / "narrow.json", config))


def test_config_requires_the_shared_baseline(tmp_path):
    config = json.loads(CONFIG.read_text())
    with pytest.raises(ValueError, match="baseline"):
        load_config(written(tmp_path / "nobase.json", {**config, "baseline": {"enabled": False}}))
    with pytest.raises(ValueError, match="collide"):
        load_config(written(tmp_path / "collide.json", {**config, "baseline": {
            "enabled": True, "label": FORWARD_LABELS[0]}}))


def test_protocol_comes_from_the_registered_member_prefix_alone():
    assert protocol_of("D/D_7.csv", 100) == "D"
    assert protocol_of("DM/DM_7.csv", 200) == "M"
    assert protocol_of("DDHMD/DDHMD_7.csv", 500) == "D"
    with pytest.raises(ValueError, match="does not reach"):
        protocol_of("D/D_7.csv", 200)


def test_enumeration_takes_every_encoded_record_in_registry_order(tmp_path):
    root, split, observations = store_and_split(tmp_path)
    assert [(entry["cell_id"], entry["nominal_checkpoint_cycles"]) for entry in observations] == \
        [(1, 100), (1, 200), (58, 100), (70, 100)]
    assert [entry["index"] for entry in observations] == [0, 1, 2, 3]
    assert [entry["split_piece"] for entry in observations] == \
        ["development", "development", "validation", "test"]
    assert [entry["nominal_protocol"] for entry in observations] == ["D", "M", "D", "D"]
    assert observations[0]["observation"].shape == (100, 2)
    assert observations[0]["observation"].dtype == np.float32


def test_enumeration_keeps_rejected_records_with_their_reason(tmp_path):
    root, split = observation_root(tmp_path), split_config(tmp_path)
    store = enumerate_observations(root, split)
    assert len(store["observations"]) == 4
    assert len(store["rejected"]) == 401
    assert {entry["status"] for entry in store["rejected"]} == {"source_curve_not_encodable"}


def test_enumeration_refuses_observation_bytes_that_changed(tmp_path):
    root, split, _ = store_and_split(tmp_path)
    path = root / "cell_1/rpt_100/observation_qv.npy"
    changed = np.load(path)
    changed[0, 1] += 0.01
    np.save(path, changed)
    with pytest.raises(ValueError, match="sha256"):
        enumerate_observations(root, split)


def test_enumeration_refuses_a_curve_that_is_not_the_frozen_encoding(tmp_path):
    root, split, _ = store_and_split(tmp_path)
    path = root / "cell_1/rpt_100/observation_qv.npy"
    np.save(path, np.load(path).astype(np.float64))
    report = root / "cell_1/rpt_100/report.json"
    written(report, {**json.loads(report.read_text()), "observation_sha256": sha256(path)})
    with pytest.raises(ValueError, match="float32"):
        enumerate_observations(root, split)


def test_sampling_draws_the_requested_count_for_every_curve(tmp_path):
    config = load_config(CONFIG)
    observations = store_and_split(tmp_path)[2]
    posterior = StubPosterior(config, observations)
    result = sample_curves(posterior, observations, config)
    assert result["sampled"] == [0, 1, 2, 3] and result["failures"] == []
    assert result["draws"].shape == (4, config["identification"]["num_samples"], 11)
    assert np.isfinite(result["draws"]).all()


def test_a_stalled_batch_falls_back_to_one_curve_at_a_time(tmp_path):
    config = load_config(CONFIG)
    _, _, observations = store_and_split(tmp_path)
    posterior = StubPosterior(config, observations, stall_batches=True)
    result = sample_curves(posterior, observations, config)
    assert result["sampled"] == [0, 1, 2, 3] and result["failures"] == []


def test_one_undrawable_curve_is_recorded_and_does_not_take_the_others_down(tmp_path):
    config = load_config(CONFIG)
    _, _, observations = store_and_split(tmp_path)
    posterior = StubPosterior(config, observations, stall_batches=True, broken_index=2)
    result = sample_curves(posterior, observations, config)
    assert result["sampled"] == [0, 1, 3]
    assert [failure["index"] for failure in result["failures"]] == [2]
    assert result["failures"][0]["stage"] == "posterior_sampling"
    assert result["failures"][0]["error"]
    assert not np.isfinite(result["draws"][2]).any()


def test_a_batch_that_returns_the_wrong_shape_is_isolated_like_a_failure(tmp_path):
    config = load_config(CONFIG)
    _, _, observations = store_and_split(tmp_path)

    class WrongShape(StubPosterior):
        def sample_batched(self, sample_shape, x, **kwargs):
            return np.zeros((3, np.asarray(x).reshape(-1, 200).shape[0], 11))

    result = sample_curves(WrongShape(config, observations), observations, config)
    assert result["sampled"] == [] and len(result["failures"]) == 4


def test_identification_takes_the_mean_and_the_two_spread_draws(tmp_path):
    config = load_config(CONFIG)
    draws = in_domain_draws(config)
    identified = select_forward_coordinates(draws, config)
    assert len(identified["candidate_coordinates"]) == len(FORWARD_LABELS) == 3
    np.testing.assert_allclose(identified["candidate_coordinates"][0], draws.mean(axis=0))
    low, high = identified["candidate_coordinates"][1:]
    assert low[SPREAD_DIMENSION] < high[SPREAD_DIMENSION]
    assert all(any(np.array_equal(row, draw) for draw in draws)
               for row in identified["candidate_coordinates"][1:])


def test_identification_refuses_draws_outside_the_joint_region(tmp_path):
    config = load_config(CONFIG)
    draws = in_domain_draws(config)
    draws[0, 7] = 0.99
    with pytest.raises(ValueError, match="region"):
        select_forward_coordinates(draws, config)


def test_baseline_uses_the_pooled_posterior_mean_when_it_is_region_valid(tmp_path):
    config = load_config(CONFIG)
    means = np.vstack([in_domain_draws(config, shift=shift).mean(axis=0) for shift in (0.0, 1e-5)])
    baseline = baseline_coordinates(means, config)
    assert baseline["mode"] == "pooled_posterior_mean"
    np.testing.assert_allclose(baseline["coordinates"], means.mean(axis=0))
    assert domain_diagnostics(baseline["coordinates"][None, :], config)["valid"][0]


def test_baseline_falls_back_to_the_nearest_curve_mean_and_says_so(tmp_path, monkeypatch):
    import calibration.sbi_0p1c_closed_loop as module

    config = load_config(CONFIG)
    means = np.vstack([in_domain_draws(config, shift=shift).mean(axis=0) for shift in (0.0, 1e-5)])
    real = domain_diagnostics

    def pooled_is_outside(values, contract):
        result = real(values, contract)
        if np.allclose(values, means.mean(axis=0)[None, :]):
            return {**result, "valid": np.zeros(len(values), dtype=bool)}
        return result

    monkeypatch.setattr(module, "domain_diagnostics", pooled_is_outside)
    baseline = baseline_coordinates(means, config)
    assert baseline["mode"] == "nearest_curve_posterior_mean"
    assert baseline["source_index"] in (0, 1)
    assert np.array_equal(baseline["coordinates"], means[baseline["source_index"]])


def test_every_solve_runs_under_the_registered_solver_and_protocol(tmp_path):
    _, _, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    seen = []

    def runner(values, contract, pilot):
        seen.append((np.array(values), dict(pilot["solver"]), pilot["output_period_s"]))
        return fake_forward(values, contract, pilot)

    tasks = [(observations[0], label, in_domain_draws(config, shift=index * 1e-5).mean(axis=0))
             for index, label in enumerate(FORWARD_LABELS)]
    results = run_solves(tasks, config, runner=runner)
    assert len(results) == 3 and all(result["status"] == "ok" for result in results)
    assert [solver for _, solver, _ in seen] == [config["solver"]] * 3
    assert [period for _, _, period in seen] == [config["output_period_s"]] * 3


def test_a_failed_solve_is_recorded_and_never_replaced(tmp_path):
    _, _, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    task = (observations[0], FORWARD_LABELS[0], in_domain_draws(config).mean(axis=0))
    results = run_solves([task], config, runner=failing_forward)
    assert results[0]["status"] == "failed"
    assert "observation" not in results[0]
    assert results[0]["error"] == "DFN did not reach a named termination"
    assert results[0]["traceback"]


def test_metric_rows_cover_every_forward_in_registry_then_label_order(tmp_path):
    _, _, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    coordinates = in_domain_draws(config).mean(axis=0)
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    tasks = [(observations[1], label, coordinates) for label in labels] + \
            [(observations[0], labels[0], coordinates)]
    rows = metric_rows(run_solves(tasks, config, runner=fake_forward), observations, config)
    assert [(row["index"], row["label"]) for row in rows] == \
        [(0, labels[0]), (1, labels[0]), (1, labels[1]), (1, labels[2]), (1, labels[3])]
    assert all(row["status"] == "ok" for row in rows)
    assert rows[0]["split_piece"] == "development" and rows[0]["nominal_protocol"] == "D"
    assert rows[1]["nominal_protocol"] == "M"
    assert rows[-1]["label"] == config["baseline"]["label"]
    for name in ("voltage_rmse_v", "capacity_delta_ah", "initial_voltage_delta_v",
                 "mean_voltage_delta_v", "common_capacity_point_fraction", "max_abs_residual_v",
                 "residual_capacity_ah_at_max", "capacity_relative_error"):
        assert rows[0][name] is not None, name
    assert rows[0]["termination_ok"] is True


def test_metric_rows_record_a_failed_forward_without_metrics(tmp_path):
    _, _, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    task = (observations[0], FORWARD_LABELS[0], in_domain_draws(config).mean(axis=0))
    rows = metric_rows(run_solves([task], config, runner=failing_forward), observations, config)
    assert rows[0]["status"] == "failed" and rows[0].get("voltage_rmse_v") is None
    assert rows[0]["error_type"] == "RuntimeError"


def test_metrics_and_summary_reduce_the_curves_by_piece_checkpoint_and_protocol(tmp_path):
    _, _, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    coordinates = in_domain_draws(config).mean(axis=0)
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    tasks = [(entry, label, coordinates) for entry in observations for label in labels]
    rows = metric_rows(run_solves(tasks, config, runner=fake_forward), observations, config)
    summary = aggregate(rows)
    assert set(summary) == {"overall", "by_piece", "by_checkpoint", "by_protocol"}
    for label in labels:
        assert summary["overall"][label]["all"]["curves"] == 4
        assert set(summary["by_piece"][label]) == {"development", "validation", "test"}
        assert summary["by_piece"][label]["development"]["curves"] == 2
        assert summary["by_checkpoint"][label]["100"]["curves"] == 3
        assert summary["by_protocol"][label]["D"]["curves"] == 3
        assert summary["overall"][label]["all"]["metrics"]["voltage_rmse_v"]["n"] == 4
    comparison = headline(summary, config)
    assert set(comparison) >= {FORWARD_LABELS[0], config["baseline"]["label"],
                               "overall_median_rms_delta_mv", "by_piece"}
    assert comparison["overall_median_rms_delta_mv"] == pytest.approx(
        (comparison[FORWARD_LABELS[0]] - comparison[config["baseline"]["label"]]) * 1000.0)


def test_curve_metrics_expose_the_worst_point_and_the_relative_capacity_gap(tmp_path):
    config = load_config(CONFIG)
    measured = curve(1, 100)
    simulated = curve(1, 100, offset=-0.05)
    entry = curve_metrics(measured, simulated, config)
    assert entry["capacity_delta_ah"] == pytest.approx(0.0, abs=1e-9)
    assert entry["max_abs_residual_v"] > 0.04
    assert 0.0 < entry["residual_capacity_ah_at_max"] <= 3.5


def test_publication_writes_every_artifact_and_refuses_to_overwrite(tmp_path):
    root, split, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    posterior = StubPosterior(config, observations)
    output = tmp_path / "results"
    report = run_closed_loop(CONFIG, split, root, tmp_path / "run", output,
                             posterior=posterior, runner=fake_forward, workers=1)
    target = Path(report["output_directory"])
    assert target == output / "closed_loop"
    for name in ("metrics.csv", "summary.json", "report.md", "failures.csv", "posterior_summary.npz",
                 "simulated_qv.npz", "rms_by_checkpoint.png", "capacity_delta.png",
                 "rms_by_piece.png", "representative_overlays.png", "manifest.json"):
        assert (target / name).is_file(), name
    assert report["counts"] == {"registry_rows": 405, "encoded_curves": 4, "rejected_records": 401,
                                "identified_curves": 4, "posterior_sampling_failures": 0,
                                "coordinate_failures": 0, "forward_solves_attempted": 16,
                                "forward_solves_ok": 16, "forward_solves_failed": 0}
    assert report["parameter_truth_available"] is False
    assert report["verdict_emitted"] is False
    assert report["acceptance_threshold"] is None
    assert report["baseline"]["mode"] == "pooled_posterior_mean"
    assert len(report["baseline"]["coordinates"]) == 11
    stored = json.loads((target / "summary.json").read_text())
    assert "files_sha256" not in stored and stored["counts"] == report["counts"]
    published = json.loads((target / "manifest.json").read_text())
    assert published["files_sha256"] == report["files_sha256"]
    assert set(published["files_sha256"]) == {
        "metrics.csv", "failures.csv", "summary.json", "report.md", "posterior_summary.npz",
        "simulated_qv.npz", "rms_by_checkpoint.png", "capacity_delta.png", "rms_by_piece.png",
        "representative_overlays.png"}
    assert all(sha256(target / name) == digest for name, digest in published["files_sha256"].items())
    metrics = list(csv.DictReader((target / "metrics.csv").open()))
    assert len(metrics) == 16
    assert {row["label"] for row in metrics} == set(config["forwards"]["labels"]) | \
        {config["baseline"]["label"]}
    arrays = np.load(target / "posterior_summary.npz")
    assert arrays["posterior_mean"].shape == (4, 11) and arrays["baseline_coordinates"].shape == (11,)
    curves = np.load(target / "simulated_qv.npz")
    assert curves["1_100_measured"].shape == (100, 2)
    assert curves["1_100_posterior_mean"].shape == (100, 2)
    with pytest.raises(FileExistsError):
        run_closed_loop(CONFIG, split, root, tmp_path / "run", output,
                        posterior=posterior, runner=fake_forward, workers=1)


def test_source_validation_failure_does_not_publish_closed_loop(tmp_path):
    root, split, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    posterior = StubPosterior(config, observations)
    output = tmp_path / "results"

    def reject_publication():
        raise RuntimeError("inference source changed during the run")

    with pytest.raises(RuntimeError, match="source changed"):
        run_closed_loop(CONFIG, split, root, tmp_path / "run", output,
                        posterior=posterior, runner=fake_forward, workers=1,
                        before_publish=reject_publication)
    assert not (output / "closed_loop").exists()


def test_publication_counts_the_failures_it_could_not_solve(tmp_path):
    root, split, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    output = tmp_path / "results"
    report = run_closed_loop(
        CONFIG, split, root, tmp_path / "run", output,
        posterior=StubPosterior(config, observations, stall_batches=True, broken_index=2),
        runner=failing_forward, workers=1)
    counts = report["counts"]
    assert counts["identified_curves"] == 3
    assert counts["posterior_sampling_failures"] == 1
    assert counts["forward_solves_attempted"] == 12 and counts["forward_solves_failed"] == 12
    failures = list(csv.DictReader((Path(report["output_directory"]) / "failures.csv").open()))
    # A forward that never produced a curve is a failure too: the file has to carry every
    # non-ok record, or an empty-looking failures.csv reads as "nothing failed" while the
    # coverage table reports the opposite.
    assert [row["stage"] for row in failures] == ["posterior_sampling"] + 12 * ["forward_solve"]
    assert len([row for row in failures if row["stage"] == "forward_solve"]) == \
        counts["forward_solves_failed"]
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    assert {row["label"] for row in failures if row["stage"] == "forward_solve"} == set(labels)
    assert PIECES == ("development", "validation", "test")


def test_one_failed_solve_among_many_is_named_by_curve_and_label(tmp_path):
    """The mixed shape: the count in the coverage table, failures.csv and metrics.csv agree."""
    root, split, observations = store_and_split(tmp_path)
    config = load_config(CONFIG)
    labels = list(config["forwards"]["labels"]) + [config["baseline"]["label"]]
    draws = sample_curves(StubPosterior(config, observations), observations, config)
    selected = {index: select_forward_coordinates(draws["draws"][index], config)
                for index in draws["sampled"]}
    index = draws["sampled"][0]
    doomed_label = config["forwards"]["labels"][-1]
    doomed = selected[index]["candidate_coordinates"][
        selected[index]["labels"].index(doomed_label)]

    def forward(coordinates, config, pilot):
        if np.array_equal(np.asarray(coordinates, dtype=float), doomed):
            raise RuntimeError("Event exceeded in initial conditions")
        return fake_forward(coordinates, config, pilot)

    report = run_closed_loop(CONFIG, split, root, tmp_path / "run", tmp_path / "results",
                             posterior=StubPosterior(config, observations), runner=forward, workers=1)
    counts = report["counts"]
    assert counts["forward_solves_failed"] == 1, "exactly the doomed coordinate may fail"
    assert counts["forward_solves_ok"] == counts["forward_solves_attempted"] - 1
    assert counts["posterior_sampling_failures"] == 0 and counts["coordinate_failures"] == 0

    directory = Path(report["output_directory"])
    failures = list(csv.DictReader((directory / "failures.csv").open()))
    assert [row["stage"] for row in failures] == ["forward_solve"]
    assert (failures[0]["cell_id"], failures[0]["label"]) == (
        str(observations[index]["cell_id"]), doomed_label)
    assert failures[0]["error_type"] == "RuntimeError"
    assert "Event exceeded in initial conditions" in failures[0]["error"]
    assert doomed_label in labels
