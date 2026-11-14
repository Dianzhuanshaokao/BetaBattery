from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import calibration.joule_mj1_endpoint_sbi_shared as shared
from project_paths import PROJECT_ROOT
from scripts import joule_mj1_endpoint_sbi_shared as shared_cli


def test_fixed_update_stream_stops_after_2000_minibatches_even_when_pass_has_multiple_batches():
    class Loader:
        batch_size = 256

        def __init__(self):
            self.passes = 0

        def __len__(self):
            return 3

        def __iter__(self):
            self.passes += 1
            return iter(("a", "b", "c"))

    class Network:
        def __init__(self):
            self.train_calls = 0
            self.eval_calls = 0

        def train(self):
            self.train_calls += 1

        def eval(self):
            self.eval_calls += 1

    class Inference:
        def __init__(self):
            self._neural_net = Network()
            self.updates = 0

        def _train_epoch(self, batches, clip_max_norm, loss_args):
            assert len(batches) == 1
            assert batches.batch_size == 256
            self.updates += 1
            return 1.25

    loader = Loader()
    inference = Inference()
    losses, stats = shared._run_exact_update_loop(
        inference,
        loader,
        updates=2000,
        clip_max_norm=21.0,
        loss_args=None,
        training_example_count=770,
    )

    assert len(losses) == inference.updates == 2000
    assert inference._neural_net.train_calls == 2000
    assert inference._neural_net.eval_calls == 1
    assert loader.passes == 667
    assert stats["optimizer_steps"] == 2000
    assert stats["training_example_count"] == 770
    assert stats["steps_per_full_data_pass"] == 3
    assert stats["full_data_passes_completed"] == 666
    assert stats["partial_pass_batches"] == 2
    assert stats["rows_dropped_per_full_pass"] == 770 - 3 * 256
    assert stats["rows_presented_total"] == 2000 * 256
    assert 2000 != 2000 * len(loader)


def test_shared_prepare_reports_all_expected_groups_without_fabricating_attempts():
    config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    report = shared.summarize_shared_pool_status(
        config,
        dataset_roots={},
        checkpoint_paths={},
    )

    assert report["status"] == "inputs_incomplete"
    assert report["initialization_semantics_compatible"] is False
    assert report["expected_endpoint_count"] == 12
    assert report["expected_attempt_count_total"] == 12000
    assert report["actual_attempt_count_total"] is None
    assert report["attempts_are_not_fabricated"] is True
    assert all(pool["status"] == "unknown" for pool in report["pools"])
    assert all(pool["actual_attempt_count"] is None for pool in report["pools"])


def test_preflight_only_accepts_zero_attempts_from_explicit_not_attempted_marker(tmp_path):
    config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    explicit = tmp_path / "cell_8"
    explicit.mkdir()
    (explicit / "not_attempted.json").write_text(
        '{"status":"not_attempted","attempts_created":false,"attempted_count":0}',
        encoding="utf-8",
    )
    incomplete = tmp_path / "cell_21"
    incomplete.mkdir()
    (incomplete / "not_attempted.json").write_text(
        '{"status":"not_attempted","attempted_count":0}', encoding="utf-8"
    )

    report = shared.summarize_shared_pool_status(
        config,
        dataset_roots={8: explicit, 21: incomplete},
        checkpoint_paths={},
    )
    records = {record["cell_id"]: record for record in report["pools"]}

    assert records[8]["status"] == "not_attempted"
    assert records[8]["expected_attempt_count"] == 1000
    assert records[8]["actual_attempt_count"] == 0
    assert records[8]["attempts_created"] is False
    assert records[21]["status"] == "not_attempted"
    assert records[21]["actual_attempt_count"] is None


def test_shared_cli_incomplete_preflight_does_not_create_model_or_train(monkeypatch, tmp_path, capsys):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "results"
    report_path = tmp_path / "preflight.json"

    def fail_if_called(*args, **kwargs):
        raise AssertionError("unresolved preflight must not train")

    monkeypatch.setattr(shared, "train_and_evaluate_shared", fail_if_called)

    result = shared_cli.main([
        "--config", str(PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"),
        "--pool", f"8={tmp_path / 'missing_pool'}",
        "--model-dir", str(model_dir),
        "--output-dir", str(output_dir),
        "--report-path", str(report_path),
        "--train",
    ])

    captured = capsys.readouterr()
    assert result == 2
    assert not model_dir.exists()
    assert not output_dir.exists()
    assert '"preflight_status": "inputs_incomplete"' in captured.out
    assert '"expected_initialization_semantics": "accepted_handoff_then_particle_projection"' in captured.out
    assert '"expected_attempt_count_total": 12000' in captured.out
    assert '"training_performed": false' in captured.out
    assert '"native_state_deserialized": false' in captured.out
    assert report_path.is_file()
    assert json.loads(report_path.read_text(encoding="utf-8"))["report_path"] == str(report_path.resolve())
    assert not model_dir.exists()
    assert not output_dir.exists()


def test_shared_cli_reports_known_attempt_total_but_no_model_or_native_load(
    monkeypatch, tmp_path, capsys
):
    config_path = PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    pool = tmp_path / "cell_8"
    pool.mkdir()
    (pool / "smoke_summary.json").write_text(
        '{"status":"completed","candidate_count_generated":1000}', encoding="utf-8"
    )
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "results"

    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("unresolved forward contract must not deserialize a P2D state")

    monkeypatch.setattr(shared, "load_endpoint_checkpoint", fail_if_loaded)
    result = shared_cli.main([
        "--config", str(config_path),
        "--pool", f"8={pool}",
        "--model-dir", str(model_dir),
        "--output-dir", str(output_dir),
    ])

    captured = capsys.readouterr()
    assert result == 0
    assert '"status": "inputs_incomplete"' in captured.out
    assert '"pool_metadata_status": "inputs_incomplete"' in captured.out
    assert '"pre_fix_diagnostic_only": 1' in captured.out
    assert '"expected_attempt_count_total": 12000' in captured.out
    assert '"known_attempt_count_sum": 1000' in captured.out
    assert not model_dir.exists()
    assert not output_dir.exists()
    report = json.loads(captured.out)
    cell_8 = next(item for item in report["pool_records"] if item["cell_id"] == 8)
    assert cell_8["generation_status"] == "completed"
    assert cell_8["initialization_semantics_status"] == "unverified"
    assert cell_8["status"] == "pre_fix_diagnostic_only"


def test_load_ready_pool_verifies_initialization_semantics_without_unbound_attempts(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    from calibration.joule_mj1_endpoint_sbi_condition import (
        EXPECTED_CONDITION_DIMENSION,
    )
    from calibration.joule_mj1_endpoint_sbi_training import FULL_NATIVE_CONDITION_SCHEMA
    from calibration.joule_mj1_endpoint_sbi_dataset import (
        CONDITION_FEATURE_NAMES,
        NATIVE_INVENTORY_NAMES,
        EndpointSbiDataset,
        save_endpoint_sbi_dataset,
    )
    from calibration.sbi_0p1c_observation import load_config

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    param_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    semantics = "accepted_handoff_then_particle_projection"
    coords = (-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2)
    physical = {name: float(index + 1) for index, name in enumerate(param_names)}
    seven_d = [-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0]
    inventories = {name: 0.1 * (index + 1) for index, name in enumerate(NATIVE_INVENTORY_NAMES)}

    feature_values = [
        8.0,
        200.0,
        1000.0,
        0.0,
        4.867e-9,
        0.9,
        0.0,
        float("nan"),
        *seven_d,
        *[inventories[name] for name in NATIVE_INVENTORY_NAMES],
        1.0,
        1.0,
    ]
    condition_features = np.asarray([feature_values, feature_values], dtype=np.float64)
    observations = np.zeros((2, 100, 2), dtype=np.float32)
    measured_qv = np.ones((100, 2), dtype=np.float32)
    candidate_spec = {
        "cell_id": 8,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "protocol_code": "M",
        "protocol_history": "DMMHD",
        "candidate_role": "posterior_validation_draw",
        "draw_index": 0,
        "initial_11d_source": "posterior_summary_mean_at_start_rpt",
        "theta_log10": seven_d,
    }
    checkpoint_path = tmp_path / "endpoint_checkpoint.json"
    checkpoint_path.write_text("{}", encoding="utf-8")
    native_condition = {
        "cell_id": 8,
        "rpt_cycle": 200,
        "source_phase": "rpt200_full_charge_after_soc_pulses",
        "source_status": "pybamm_solution",
        "source_member": "DMMHD/DMMHD_8.csv",
        "model_time_s": 1000.0,
        "soc_zero_anchor_discharge_capacity_ah": None,
        "mechanical_lam_increment_mol": 0.0,
        "sei_reference_thickness_m": 4.867e-9,
        "seven_d_log10_values": seven_d,
        "seven_d_role": "posterior_validation_draw",
        "accessible_fraction": 0.9,
        "native_inventories_before": inventories,
        "material_volume_porosity_candidate": True,
        "positive_current_candidate": True,
    }
    attempts = tuple(
        {
            "candidate_id": cid,
            "status": "completed",
            "sampling_coordinates_11d": list(coords),
            "physical_parameters_by_name": dict(physical),
            "elapsed_s": 1.0,
            "initialization_semantics": semantics,
        }
        for cid in (0, 1)
    )
    diagnostics = tuple(
        {
            "initialization_semantics": semantics,
            "corrected_state": {"initialization_semantics": semantics},
            "runner_diagnostics": {"initialization_semantics": semantics},
        }
        for _ in (0, 1)
    )
    dataset = EndpointSbiDataset(
        candidate_ids=np.asarray([0, 1], dtype=np.int64),
        sampling_coordinates=np.asarray([coords, coords], dtype=np.float64),
        physical_parameters=np.asarray(
            [[physical[name] for name in param_names]] * 2, dtype=np.float64
        ),
        parameter_names=param_names,
        observations=observations,
        condition_features=condition_features,
        condition_feature_names=CONDITION_FEATURE_NAMES,
        native_condition=native_condition,
        measured_condition_qv=measured_qv,
        train_ids=np.asarray([0], dtype=np.int64),
        validation_ids=np.asarray([1], dtype=np.int64),
        attempts=attempts,
        diagnostics=diagnostics,
        metadata={
            "experiment": "SBI_endpoint_conditioned",
            "status": "endpoint_conditioned_simulation_dataset_complete",
            "initialization_semantics": semantics,
            "candidate_count": 2,
            "completed_count": 2,
        },
    )
    dataset_root = tmp_path / "cell_8"
    save_endpoint_sbi_dataset(dataset, dataset_root)
    (dataset_root / "smoke_summary.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "sampling_mode": "prior",
                "candidate_count_requested": 2,
                "candidate_count_generated": 2,
                "success_count": 2,
                "initialization_semantics": semantics,
                "checkpoint": checkpoint_path.as_posix(),
                "prior_report": {"seed": 1008, "requested_count": 2},
                "candidate_spec": candidate_spec,
            }
        ),
        encoding="utf-8",
    )

    fake_context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member="DMMHD/DMMHD_8.csv",
        model_time_s=1000.0,
        soc_zero_anchor_discharge_capacity_ah=None,
        mechanical_lam_increment_mol=0.0,
        sei_reference_thickness_m=4.867e-9,
        seven_d_log10_values=tuple(seven_d),
        boundary=SimpleNamespace(accessible_fraction=0.9),
        source_state_provenance={
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
    )
    fake_condition = SimpleNamespace(
        dimension=EXPECTED_CONDITION_DIMENSION,
        cell_id=8,
        schema=FULL_NATIVE_CONDITION_SCHEMA,
        context_metadata={"source_protocol_history": "DMMHD"},
    )

    monkeypatch.setattr(shared, "_read_candidate_spec", lambda entry: dict(candidate_spec))
    monkeypatch.setattr(shared, "load_endpoint_checkpoint", lambda path: object())
    monkeypatch.setattr(
        shared.NativeEndpointContext, "from_rpt_checkpoint", staticmethod(lambda ckpt: fake_context)
    )
    monkeypatch.setattr(shared, "_native_inventory_totals", lambda ctx: dict(inventories))
    monkeypatch.setattr(shared, "extract_endpoint_native_condition", lambda ctx: fake_condition)
    obs_dir = tmp_path / "data" / "LG_MJ1" / "observations" / "cell_8" / "rpt_200"
    obs_dir.mkdir(parents=True, exist_ok=True)
    np.save(obs_dir / "observation_qv.npy", measured_qv)
    (obs_dir / "report.json").write_text(
        json.dumps(
            {
                "cell_id": 8,
                "nominal_checkpoint_cycles": 200,
                "source_member": "DMMHD/DMMHD_8.csv",
            }
        ),
        encoding="utf-8",
    )

    entry = {
        "cell_id": 8,
        "group": "train",
        "protocol_code": "M",
        "protocol_history": "DMMHD",
        "source_11d_role": "posterior_summary_mean_at_start_rpt",
        "source_7d_role": "posterior_validation_draw",
        "source_7d_draw_index": 0,
        "source_7d_spec_path": "unused.json",
    }
    pool = shared._load_ready_pool(
        8,
        entry,
        dataset_root,
        checkpoint_path,
        tmp_path / "data",
        expected_attempts=2,
        seed_base=1000,
        initial_11d={"sampling_coordinates": list(coords)},
        expected_initialization_semantics=semantics,
    )

    assert pool["status"] == "completed"
    assert pool["success_count"] == 2
    assert pool["initialization_semantics"] == semantics
    assert pool["query_provenance"]["cell_id"] == 8


def test_train_shared_flow_updates_runs_real_npe_c_and_evaluator():
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    from calibration.joule_mj1_endpoint_sbi_evaluation import (
        estimate_raw_prior_domain,
        raw_posterior_domain_report,
    )
    from calibration.joule_mj1_endpoint_sbi_train import (
        EndpointSbiPosterior,
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from calibration.joule_mj1_endpoint_sbi_training import FULL_NATIVE_CONDITION_SCHEMA
    from calibration.sbi_0p1c_observation import load_config
    from calibration.sbi_0p1c_posterior import build_prior
    from calibration.sbi_0p1c_prior import sample_prior

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    author_prior = load_config("configs/internal/sbi_0p1c.json")
    recipe = load_registered_training_recipe(PROJECT_ROOT / "configs/sbi_0p1c_posterior.json")
    names = tuple(f"f_{i}" for i in range(188))
    units = tuple("u" for _ in range(188))
    blocks = ({"name": "native", "start": 0, "stop": 188},)
    spec = build_endpoint_estimator_spec(
        recipe["flow"],
        prior_config=prior_config,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema=FULL_NATIVE_CONDITION_SCHEMA,
    )
    theta, _ = sample_prior(prior_config, 16, seed=0)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(16, 388)).astype(np.float32)

    training_recipe = dict(recipe["training"])
    training_recipe["training_batch_size"] = 8
    network, losses, stats = shared.train_shared_flow_updates(
        spec,
        build_prior(prior_config, "cpu"),
        theta.astype(np.float32),
        x,
        training_recipe=training_recipe,
        updates=3,
        seed=0,
        device="cpu",
    )
    assert len(losses) == 3
    assert stats["optimizer_steps"] == 3

    direct = DirectPosterior(
        posterior_estimator=network,
        prior=build_prior(prior_config, "cpu"),
    )
    posterior = EndpointSbiPosterior(
        direct,
        prior_config,
        device="cpu",
        observation_dim=shared.EXPECTED_INPUT_DIMENSION,
    )
    prior_report = estimate_raw_prior_domain(author_prior, prior_config, sample_count=50, seed=0)
    row_mapping = [
        {
            "group": "validation",
            "cell_id": 12 if i < 8 else 38,
            "pool_candidate_id": i % 8,
            "pool_row": i % 8,
            "group_row_id": i,
            "composite_row_id": i,
        }
        for i in range(16)
    ]
    eval_report = shared._evaluate_shared_group(
        posterior,
        "validation",
        {"theta": theta.astype(np.float32), "x": x},
        prior_nll=prior_report["prior_only_negative_log_density"],
        shuffle_seed=1,
        row_mapping=row_mapping,
    )
    assert eval_report["count"] == 16
    assert set(eval_report["by_cell"]) == {"12", "38"}
    domain_report = raw_posterior_domain_report(
        posterior,
        x[0],
        author_config=author_prior,
        registered_config=prior_config,
        count=4,
        seed=0,
        max_time_s=30.0,
    )
    assert domain_report["status"] == "raw_flow_samples_complete"


def test_prepare_shared_inputs_and_serialize_pool_index_publish_roundtrip(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from calibration.joule_mj1_endpoint_sbi_train import (
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from calibration.joule_mj1_endpoint_sbi_training import FULL_NATIVE_CONDITION_SCHEMA
    from calibration.sbi_0p1c_observation import load_config
    from calibration.sbi_0p1c_posterior import build_prior
    from calibration.sbi_0p1c_prior import sample_prior

    config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    param_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    theta_draws, _ = sample_prior(prior_config, 2, seed=0)
    names = tuple(f"f_{i}" for i in range(188))
    units = tuple("u" for _ in range(188))
    blocks = [{"name": "native", "start": 0, "stop": 188}]
    scaler_payload = {
        "condition_dimension": 188,
        "training_cell_ids": list(config["cell_groups"]["train"]),
        "field_names": list(names),
        "field_units": list(units),
        "blocks": blocks,
        "layout_signature": "test_sig",
    }
    fake_scaler = SimpleNamespace(
        transform=lambda _cond: np.zeros(188, dtype=np.float32),
        to_dict=lambda: dict(scaler_payload),
        field_names=names,
        field_units=units,
    )
    dataset = SimpleNamespace(
        parameter_names=param_names,
        sampling_coordinates=theta_draws.astype(np.float64),
        observations=np.zeros((2, 100, 2), dtype=np.float32),
        candidate_ids=np.asarray([0, 1], dtype=np.int64),
        measured_condition_qv=np.zeros((100, 2), dtype=np.float32),
    )

    monkeypatch.setattr(
        shared,
        "summarize_shared_pool_status",
        lambda *a, **k: {"status": "pool_metadata_compatible"},
    )
    monkeypatch.setattr(
        shared,
        "_read_start_11d_source",
        lambda _cfg, _entry: {"sampling_coordinates": theta_draws[0].tolist()},
    )
    monkeypatch.setattr(
        shared,
        "_load_ready_pool",
        lambda cell_id, entry, root, checkpoint, **kwargs: {
            "cell_id": cell_id,
            "group": entry["group"],
            "status": "completed",
            "actual_attempt_count": 1000,
            "success_count": 2,
            "initialization_semantics": config["expected_initialization_semantics"],
            "dataset": dataset,
            "native_condition": object(),
        },
    )
    monkeypatch.setattr(
        shared, "fit_endpoint_condition_scaler", lambda *a, **k: fake_scaler
    )

    roots = {int(ep["cell_id"]): tmp_path / f"cell_{ep['cell_id']}" for ep in config["cell_endpoints"]}
    ckpts = {int(ep["cell_id"]): tmp_path / f"ckpt_{ep['cell_id']}.json" for ep in config["cell_endpoints"]}
    prepared = shared.prepare_shared_inputs(config, dataset_roots=roots, checkpoint_paths=ckpts)

    assert prepared["status"] == "inputs_ready"
    pool_index = shared._serialize_pool_index(prepared)
    assert pool_index["cell_groups"] == config["cell_groups"]
    assert len(pool_index["row_mapping"]) == 24

    recipe = load_registered_training_recipe(PROJECT_ROOT / "configs/sbi_0p1c_posterior.json")
    spec = build_endpoint_estimator_spec(
        recipe["flow"],
        prior_config=prior_config,
        condition_dim=188,
        condition_feature_names=names,
        condition_feature_units=units,
        condition_blocks=blocks,
        condition_schema=FULL_NATIVE_CONDITION_SCHEMA,
    )
    training_recipe = dict(recipe["training"])
    training_recipe["training_batch_size"] = 4
    network, losses, _ = shared.train_shared_flow_updates(
        spec,
        build_prior(prior_config, "cpu"),
        prepared["groups"]["train"]["theta"],
        prepared["groups"]["train"]["x"],
        training_recipe=training_recipe,
        updates=2,
        seed=0,
        device="cpu",
    )
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "results"
    published = shared._publish_shared_run(
        model_dir=model_dir,
        output_dir=output_dir,
        network=network,
        estimator_spec={**spec, "condition_scaler": scaler_payload},
        training_report={"status": "ok"},
        evaluation_report={"status": "ok"},
        input_index=pool_index,
        update_losses=losses,
    )
    assert published["status"] == "shared_endpoint_training_and_evaluation_complete"
    assert (model_dir / "estimator.pt").is_file()
    assert (model_dir / "estimator_spec.json").is_file()
    assert (output_dir / "shared_input_index.json").is_file()
    assert (output_dir / "training_report.json").is_file()
    assert (output_dir / "evaluation_report.json").is_file()
