from __future__ import annotations

import math
import json
from pathlib import Path

import numpy as np
import pytest

import identification_11d.endpoint_evaluation as evaluation
from data_processing.mj1_raw_qv import load_config


BASE_COORDINATES = np.asarray(
    [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2],
    dtype=np.float64,
)
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prior_config():
    return load_config(ROOT / "configs/sbi_0p1c_prior.json")


class _LinearLogDensity:
    observation_dim = 2

    def estimator_log_prob(self, theta, x):
        import torch

        return -(theta[:, 0] + x[:, 0])


class _Linear200LogDensity(_LinearLogDensity):
    observation_dim = 200


def test_pairwise_nll_keeps_theta_x_pairing_and_source_ids():
    records = evaluation.pairwise_negative_log_density(
        _LinearLogDensity(),
        theta=np.asarray([[1.0] + [0.0] * 10, [3.0] + [0.0] * 10]),
        observations=np.asarray([[2.0, 0.0], [5.0, 0.0]]),
        candidate_ids=np.asarray([11, 27]),
        condition_candidate_ids=np.asarray([11, 27]),
        batch_size=1,
    )

    assert records == [
        {"candidate_id": 11, "condition_candidate_id": 11, "negative_log_density": 3.0},
        {"candidate_id": 27, "condition_candidate_id": 27, "negative_log_density": 8.0},
    ]


def test_raw_prior_report_uses_author_box_normalizer_and_reports_nested_domains(
    monkeypatch,
):
    author = {"name": "author"}
    registered = {"name": "registered"}
    bounds = np.tile(np.asarray([0.0, 1.0]), (11, 1))
    monkeypatch.setattr(evaluation, "validate_prior", lambda config: bounds)

    def diagnostics(points, config):
        count = len(points)
        # The fourth draw fails the registered box and geometry; the third fails
        # OCV. The first two are in the joint physical region.
        outside_box = np.zeros(count, dtype=bool)
        outside_geometry = np.zeros(count, dtype=bool)
        outside_geometry[3] = True
        outside_ocv = np.zeros(count, dtype=bool)
        outside_ocv[2] = True
        if config is registered:
            outside_box[3] = True
        valid = ~(outside_box | outside_geometry | outside_ocv)
        return {
            "outside_box": outside_box,
            "outside_geometry": outside_geometry,
            "outside_ocv": outside_ocv,
            "valid": valid,
            "nonfinite": np.zeros(count, dtype=bool),
        }

    monkeypatch.setattr(evaluation, "domain_diagnostics", diagnostics)
    monkeypatch.setattr(
        evaluation,
        "_uniform_box_draws",
        lambda bounds, count, seed: np.full((count, 11), 0.5),
    )

    result = evaluation.estimate_raw_prior_domain(
        author,
        registered,
        sample_count=4,
        seed=9,
    )

    assert result["author_box"]["sample_count"] == 4
    assert result["registered_sampling_box"]["count"] == 3
    assert result["joint_physical_domain"]["count"] == 2
    assert result["joint_physical_domain"]["proportion"] == 0.5
    assert result["prior_only_negative_log_density"] == pytest.approx(math.log(0.5))
    assert result["normalizer_monte_carlo_standard_error"] == pytest.approx(0.25)


def test_raw_posterior_domain_report_counts_unfiltered_draws(monkeypatch):
    import torch

    author = {"name": "author"}
    registered = {"name": "registered"}
    author_bounds = np.tile(np.asarray([0.0, 1.0]), (11, 1))
    registered_bounds = np.tile(np.asarray([0.1, 0.9]), (11, 1))
    monkeypatch.setattr(
        evaluation,
        "validate_prior",
        lambda config: author_bounds if config is author else registered_bounds,
    )
    monkeypatch.setattr(
        evaluation,
        "domain_diagnostics",
        lambda points, config: {"valid": np.asarray([True, False, False, False])},
    )
    points = np.full((4, 11), 0.5)
    points[1, 0] = 1.5
    points[2, 0] = 0.95
    points[3, 0] = np.nan

    class RawSampler:
        def sample_batched(self, shape, x, **kwargs):
            assert kwargs["reject_outside_prior"] is False
            assert tuple(shape) == (4,)
            return torch.as_tensor(points[:, None, :], dtype=torch.float32)

    class Posterior:
        observation_dim = 200
        _posterior = RawSampler()

    result = evaluation.raw_posterior_domain_report(
        Posterior(), np.zeros((100, 2), dtype=np.float32),
        author_config=author, registered_config=registered, count=4, seed=12,
    )

    assert result["finite"]["proportion"] == 0.75
    assert result["author_box"]["proportion"] == 0.5
    assert result["registered_sampling_box"]["proportion"] == 0.25
    assert result["joint_physical_domain"]["proportion"] == 0.25
    assert result["rejection_applied"] is False


def test_condition_shuffle_is_deterministic_and_permutates_only_observations():
    first = evaluation.shuffled_condition_pairs(
        np.asarray([[1.0] + [0.0] * 10, [2.0] + [0.0] * 10, [3.0] + [0.0] * 10]),
        np.asarray([[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
        np.asarray([10, 20, 30]),
        seed=7,
    )
    second = evaluation.shuffled_condition_pairs(
        np.asarray([[1.0] + [0.0] * 10, [2.0] + [0.0] * 10, [3.0] + [0.0] * 10]),
        np.asarray([[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]]),
        np.asarray([10, 20, 30]),
        seed=7,
    )

    assert np.array_equal(first[0], second[0])
    assert sorted(first[0].tolist()) == [10, 20, 30]
    assert first[1].shape == (3, 2)


def test_model_selection_uses_validation_pairwise_nll_only():
    selected = evaluation.select_model_by_validation_nll(
        {
            "five_thousand": {"validation_nll": {"mean": 2.0}, "train_nll": {"mean": -9.0}},
            "two_thousand": {"validation_nll": {"mean": 1.5}, "train_nll": {"mean": -3.0}},
        }
    )

    assert selected == "two_thousand"


def test_draw0_candidate_document_keeps_all_11d_and_source_qualification(
    prior_config,
):
    document = evaluation.build_draw0_candidate_document(
        BASE_COORDINATES,
        prior_config=prior_config,
        selected_model={
            "name": "two_thousand",
            "artifact_dir": "model/11D/endpoint_sbi_epochs_two_thousand_47045",
            "epochs": 2000,
            "validation_nll": -1.5,
            "name": "two_thousand",
            "weight_path": "model/11D/endpoint_sbi_epochs_two_thousand_47045/estimator.pt",
            "validation_negative_log_density": -1.5,
            "selection_evidence_path": "results/MSCC/endpoint_sbi_evaluation/evaluation_report.json",
        },
        query_provenance={
            "cell_id": 1,
            "rpt_cycle": 200,
            "query_qv_array_equal_to_registered_observation": True,
            "source_identity_verified": False,
            "measured_q0_event_verified": False,
            "source_matched": False,
        },
    )

    assert document["schema_version"] == 1
    assert document["purpose"] == "endpoint_rpt200_qv_conditioned_11d_candidate"
    assert document["draw_index"] == 0
    assert len(document["sampling_coordinates_11d"]) == 11
    assert len(document["physical_parameters_by_name"]) == 11
    assert document["query_provenance"]["source_identity_verified"] is False
    assert document["query_provenance"]["measured_q0_event_verified"] is False
    assert document["source"]["selection_evidence_path"].endswith("evaluation_report.json")
    assert document["source_matched"] is False
    assert "sha256" not in str(document).lower()


def test_observation_match_reports_exact_equality_and_does_not_upgrade_event():
    source = np.arange(200, dtype=np.float32).reshape(100, 2)
    exact = evaluation.compare_qv_observations(source, source.copy())
    changed = source.copy()
    changed[2, 1] += np.float32(1e-4)
    different = evaluation.compare_qv_observations(source, changed)

    assert exact["array_equal"] is True
    assert exact["max_abs_diff"] == 0.0
    assert exact["q0_event_verified"] is False
    assert different["array_equal"] is False
    assert different["max_abs_diff"] == pytest.approx(1e-4, abs=2e-7)


def _fixed_endpoint_dataset(candidate_ids, theta, observation_offset, attempts, context):
    observations = np.zeros((len(candidate_ids), 100, 2), dtype=np.float32)
    observations[:, :, 0] = np.linspace(0.0, 0.9, 100, dtype=np.float32)[None, :]
    observations[:, :, 1] = np.float32(observation_offset)
    return type(
        "Dataset",
        (),
        {
            "candidate_ids": np.asarray(candidate_ids, dtype=np.int64),
            "sampling_coordinates": np.asarray(theta, dtype=np.float64),
            "observations": observations,
            "measured_condition_qv": observations[0].copy(),
            "attempts": tuple(attempts),
            "metadata": {"candidate_count": len(attempts)},
            "native_condition": context,
            "train_ids": np.asarray(candidate_ids[:1], dtype=np.int64),
            "validation_ids": np.asarray(candidate_ids[1:], dtype=np.int64),
            "success_count": len(candidate_ids),
        },
    )()


def _attempts(theta_rows, statuses, *, first_candidate_id=0):
    return [
        {
            "candidate_id": first_candidate_id + index,
            "sampling_coordinates_11d": np.asarray(row, dtype=float).tolist(),
            "status": status,
        }
        for index, (row, status) in enumerate(zip(theta_rows, statuses, strict=True))
    ]


def test_fixed_endpoint_test_uses_all_successes_and_attempt_denominator():
    theta = np.stack([BASE_COORDINATES + np.asarray([0.01 * i] + [0.0] * 10) for i in range(3)])
    failed_theta = BASE_COORDINATES + np.asarray([0.05] + [0.0] * 10)
    test_attempts = _attempts(
        [*theta, failed_theta], ["completed", "completed", "completed", "forward_failed"]
    )
    reference_theta = np.stack(
        [BASE_COORDINATES + np.asarray([-0.01 * i - 0.1] + [0.0] * 10) for i in range(3)]
    )
    reference_attempts = _attempts(reference_theta, ["completed"] * 3)
    context = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "source_phase": "rpt200_full_charge_after_soc_pulses",
        "seven_d_role": "interval_posterior_mean",
        "source_identity_verified": False,
        "measured_q0_event_verified": False,
    }
    test = _fixed_endpoint_dataset([0, 1, 2], theta, 0.2, test_attempts, context)
    reference = _fixed_endpoint_dataset([0, 1, 2], reference_theta, 0.2, reference_attempts, context)

    report = evaluation.evaluate_fixed_endpoint_test(
        _Linear200LogDensity(),
        test,
        reference,
        prior_report={"prior_only_negative_log_density": 6.25},
        query_provenance={"source_identity_verified": False, "measured_q0_event_verified": False},
        selected_model={"artifact_dir": "selected-2000", "epochs": 2000},
        shuffle_seed=123,
    )

    assert report["status"] == "independent_test_complete"
    assert report["attempt_denominator"] == 4
    assert report["success_count"] == 3
    assert report["failure_counts_by_status"]["forward_failed"] == 1
    assert report["test"]["pairwise_nll"]["count"] == 3
    assert report["test"]["prior_only_baseline"]["count"] == 3
    assert report["selection_frozen"] is True
    assert report["test_used_for_training"] is False
    assert report["test_used_for_model_selection"] is False
    assert report["synthetic_generating_coordinates_available"] is True
    assert report["parameter_truth_available"] is False
    assert report["forward_semantics_comparison"]["status"] == "unverified_both_missing"


def test_fixed_endpoint_test_rejects_any_attempt_coordinate_overlap():
    train_theta = np.stack([BASE_COORDINATES, BASE_COORDINATES + np.asarray([0.1] + [0.0] * 10)])
    test_theta = np.stack([BASE_COORDINATES + np.asarray([0.2] + [0.0] * 10)])
    reference_attempts = _attempts(
        [*train_theta], ["completed", "completed"], first_candidate_id=100
    )
    # A failed test attempt still overlaps a reference attempt. Local candidate
    # IDs intentionally differ; coordinates are the identity check.
    failed_test_attempt = _attempts(
        [train_theta[0]], ["forward_failed"], first_candidate_id=901
    )[0]
    test_attempts = _attempts(test_theta, ["completed"], first_candidate_id=900)
    test = _fixed_endpoint_dataset(
        [900], test_theta, 0.2, [*test_attempts, failed_test_attempt], {"cell_id": 1, "rpt_cycle": 200}
    )
    reference = _fixed_endpoint_dataset(
        [100, 101], train_theta, 0.1, reference_attempts, {"cell_id": 1, "rpt_cycle": 200}
    )

    report = evaluation.evaluate_fixed_endpoint_test(
        _LinearLogDensity(),
        test,
        reference,
        prior_report={"prior_only_negative_log_density": 6.25},
        query_provenance={},
        selected_model={"artifact_dir": "selected-2000", "epochs": 2000},
        shuffle_seed=123,
    )

    assert report["status"] == "independence_rejected_coordinate_overlap"
    assert report["attempt_denominator"] == 2
    assert report["coordinate_overlap"]["overlap_test_attempt_count"] == 1
    assert [
        row["test_candidate_id"] for row in report["coordinate_overlap"]["overlaps"]
    ] == [901]
    assert "test" not in report


def test_corrected_forward_vs_legacy_missing_semantics_is_not_scored():
    theta = np.stack([BASE_COORDINATES, BASE_COORDINATES + np.asarray([0.01] + [0.0] * 10)])
    test = _fixed_endpoint_dataset(
        [0, 1], theta, 0.2, _attempts(theta, ["completed", "completed"]),
        {"cell_id": 1, "rpt_cycle": 200, "source_phase": "rpt200_full_charge_after_soc_pulses"},
    )
    reference_theta = theta + np.asarray([[-0.2] + [0.0] * 10, [-0.2] + [0.0] * 10])
    reference = _fixed_endpoint_dataset(
        [0, 1], reference_theta, 0.2,
        _attempts(reference_theta, ["completed", "completed"]),
        {"cell_id": 1, "rpt_cycle": 200, "source_phase": "rpt200_full_charge_after_soc_pulses"},
    )
    test.diagnostics = tuple(
        {
            "initialization_semantics": "accepted_handoff_then_particle_projection",
            "corrected_state": {
                "initialization_semantics": "accepted_handoff_then_particle_projection"
            },
            "runner_diagnostics": {
                "initialization_semantics": "accepted_handoff_then_particle_projection"
            },
        }
        for _ in range(2)
    )

    class NeverScore:
        def estimator_log_prob(self, *args, **kwargs):
            raise AssertionError("a forward-semantics mismatch must return before scoring")

    report = evaluation.evaluate_fixed_endpoint_test(
        NeverScore(),
        test,
        reference,
        prior_report={"prior_only_negative_log_density": 6.25},
        query_provenance={},
        selected_model={"artifact_dir": "selected-2000", "epochs": 2000},
        shuffle_seed=123,
        test_smoke_summary={
            "metadata": {"initialization_semantics": "accepted_handoff_then_particle_projection"}
        },
    )

    assert report["status"] == "forward_semantics_mismatch"
    comparison = report["forward_semantics_comparison"]
    assert comparison["status"] == "forward_semantics_mismatch"
    assert comparison["test"]["value"] == "accepted_handoff_then_particle_projection"
    assert comparison["reference"]["status"] == "unverified_missing"
    assert "test" not in report


def test_real_handoff_diagnostic_documents_mismatch_against_legacy_reference():
    from identification_11d.endpoint_dataset import load_endpoint_sbi_dataset

    diagnostic_root = ROOT / "results/MSCC/endpoint_handoff_diagnostic/cell_8"
    reference_root = ROOT / "results/MSCC/endpoint_sbi_prior_1000_47040"
    if not all(
        (path / name).is_file()
        for path in (diagnostic_root, reference_root)
        for name in ("manifest.json", "smoke_summary.json")
    ):
        pytest.skip("read-only producer-output integration fixture is not present in this checkout")

    diagnostic = load_endpoint_sbi_dataset(diagnostic_root)
    reference = load_endpoint_sbi_dataset(reference_root)
    assert "initialization_semantics" not in diagnostic.native_condition
    diagnostic_summary = json.loads(
        (diagnostic_root / "smoke_summary.json").read_text(encoding="utf-8")
    )
    reference_summary = json.loads(
        (reference_root / "smoke_summary.json").read_text(encoding="utf-8")
    )

    comparison = evaluation.compare_forward_semantics(
        diagnostic,
        reference,
        test_smoke_summary=diagnostic_summary,
        reference_smoke_summary=reference_summary,
    )

    assert comparison["status"] == "forward_semantics_mismatch"
    assert comparison["test"]["value"] == "accepted_handoff_then_particle_projection"
    assert comparison["reference"]["status"] == "unverified_missing"
    evidence_sources = {
        item["source"].split(".")[0].split("[")[0]
        for item in comparison["test"]["evidence"]
    }
    assert {"manifest", "smoke_summary", "attempts", "sample_diagnostics"} <= evidence_sources


def test_generalization_cli_keeps_test_out_of_training_and_model_selection(
    monkeypatch, tmp_path
):
    import identification_11d.endpoint_evaluation as evaluation_module

    context = {
        "cell_id": 1,
        "rpt_cycle": 200,
        "source_phase": "rpt200_full_charge_after_soc_pulses",
        "seven_d_role": "interval_posterior_mean",
        "source_identity_verified": False,
        "measured_q0_event_verified": False,
    }
    test_theta = np.stack(
        [BASE_COORDINATES + np.asarray([0.02 * i + 0.3] + [0.0] * 10) for i in range(3)]
    )
    reference_theta = np.stack(
        [BASE_COORDINATES + np.asarray([-0.02 * i - 0.1] + [0.0] * 10) for i in range(3)]
    )
    test = _fixed_endpoint_dataset(
        [0, 1, 2], test_theta, 0.2,
        _attempts([*test_theta, BASE_COORDINATES + np.asarray([0.4] + [0.0] * 10)],
                  ["completed", "completed", "completed", "forward_failed"]),
        context,
    )
    reference = _fixed_endpoint_dataset(
        [0, 1, 2], reference_theta, 0.2,
        _attempts(reference_theta, ["completed"] * 3), context,
    )
    query = {
        "cell_id": 1, "rpt_cycle": 200,
        "source_identity_verified": False,
        "measured_q0_event_verified": False,
        "source_matched": False,
    }
    selected_model = {
        "name": "epochs_2000",
        "epochs": 2000,
        "validation_negative_log_density": 13.55,
        "input_contract": {"observation_dimension": 200, "condition_dimension": 0},
        "forward_scope_note": "Evaluated against the historical reference forward semantics only.",
    }
    report = evaluation_module.evaluate_fixed_endpoint_test(
        _Linear200LogDensity(),
        test,
        reference,
        prior_report={"prior_only_negative_log_density": 6.25},
        query_provenance=query,
        selected_model=selected_model,
        shuffle_seed=0,
        raw_posterior_domain={"status": "raw_flow_samples_complete"},
    )

    assert report["status"] == "independent_test_complete"
    assert report["forward_semantics_comparison"]["status"] == "unverified_both_missing"
    assert report["selected_model"]["input_contract"]["observation_dimension"] == 200
    assert "historical reference forward" in report["selected_model"]["forward_scope_note"]
    assert report["attempt_denominator"] == 4
    assert report["success_count"] == 3
    assert report["test"]["pairwise_nll"]["count"] == 3
    assert report["selection_frozen"] is True
    assert report["test_used_for_training"] is False
    assert report["test_used_for_model_selection"] is False
