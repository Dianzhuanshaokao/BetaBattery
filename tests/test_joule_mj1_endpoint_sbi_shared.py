from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import identification_11d.endpoint_shared as shared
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

    from identification_11d.endpoint_condition import (
        EXPECTED_CONDITION_DIMENSION,
    )
    from identification_11d.endpoint_training import FULL_NATIVE_CONDITION_SCHEMA
    from identification_11d.endpoint_dataset import (
        CONDITION_FEATURE_NAMES,
        NATIVE_INVENTORY_NAMES,
        EndpointSbiDataset,
        save_endpoint_sbi_dataset,
    )
    from data_processing.mj1_raw_qv import load_config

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

    from identification_11d.endpoint_evaluation import (
        estimate_raw_prior_domain,
        raw_posterior_domain_report,
    )
    from identification_11d.endpoint_train import (
        EndpointSbiPosterior,
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from identification_11d.endpoint_training import FULL_NATIVE_CONDITION_SCHEMA
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_posterior import build_prior
    from identification_11d.startpoint_prior import sample_prior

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

    from identification_11d.endpoint_train import (
        build_endpoint_estimator_spec,
        load_registered_training_recipe,
    )
    from identification_11d.endpoint_training import FULL_NATIVE_CONDITION_SCHEMA
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_posterior import build_prior
    from identification_11d.startpoint_prior import sample_prior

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


def test_shared_ablation_svd_projection_and_target_cell_finetune_roundtrip(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from identification_11d.endpoint_condition import (
        extract_endpoint_native_condition,
    )
    from identification_11d.endpoint_training import (
        PROJECTED_NATIVE_CONDITION_SCHEMA,
    )
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    base_config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    ablation_config = {
        **base_config,
        "experiment": "SBI_endpoint_shared_ablation",
        "condition_projection": {"mode": "svd", "rank": 3},
        "training": {
            **base_config["training"],
            "updates": 4,
            "seed": 0,
            "device": "cpu",
            "training_batch_size": 32,
        },
        "model_artifact_root": str(tmp_path / "ablation_model"),
        "results_root": str(tmp_path / "ablation_results"),
    }
    assert shared.load_shared_config_dict(ablation_config)["condition_projection"]["rank"] == 3

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    param_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    theta_draws, _ = sample_prior(prior_config, 20, seed=7)
    rng = np.random.default_rng(11)

    pools_by_cell = {}
    for idx, entry in enumerate(ablation_config["cell_endpoints"]):
        cell_id = int(entry["cell_id"])
        group = entry["group"]
        base_cond = extract_endpoint_native_condition(
            _context(cell_id=cell_id, state_offset=float(cell_id) * 0.25)
        )
        vals = base_cond.values.copy()
        vals[10] += float((idx + 1) ** 2) * 0.01
        vals[165] += float(np.sin(idx + 1)) * 1e-4
        cond = replace(base_cond, values=vals)
        qv = rng.normal(0.0, 0.05, size=(20, 100, 2)).astype(np.float32)
        ds = SimpleNamespace(
            parameter_names=param_names,
            sampling_coordinates=theta_draws.astype(np.float64),
            observations=qv,
            candidate_ids=np.arange(20, dtype=np.int64),
            measured_condition_qv=np.zeros((100, 2), dtype=np.float32),
        )
        pools_by_cell[cell_id] = {
            "cell_id": cell_id,
            "group": group,
            "status": "completed",
            "actual_attempt_count": 1000,
            "success_count": 20,
            "initialization_semantics": ablation_config["expected_initialization_semantics"],
            "dataset": ds,
            "native_condition": cond,
        }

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
        lambda cell_id, entry, root, checkpoint, **kwargs: pools_by_cell[int(cell_id)],
    )

    roots = {int(ep["cell_id"]): tmp_path / f"cell_{ep['cell_id']}" for ep in ablation_config["cell_endpoints"]}
    ckpts = {int(ep["cell_id"]): tmp_path / f"ckpt_{ep['cell_id']}.json" for ep in ablation_config["cell_endpoints"]}
    prepared = shared.prepare_shared_inputs(ablation_config, dataset_roots=roots, checkpoint_paths=ckpts)
    assert prepared["status"] == "inputs_ready"
    assert prepared["report"]["condition_dimension"] == 3
    assert prepared["report"]["network_input_dimension"] == 203
    assert prepared["groups"]["train"]["x"].shape[1] == 203

    model_dir = tmp_path / "ablation_model"
    results_dir = tmp_path / "ablation_results"
    config_file = tmp_path / "ablation_config.json"
    config_file.write_text(json.dumps(ablation_config), encoding="utf-8")
    # Also make training batch size small enough for tiny unit test rows if needed via override.
    res = shared.train_and_evaluate_shared(
        prepared,
        ablation_config,
        config_path=config_file,
        model_dir=model_dir,
        output_dir=results_dir,
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert res["updates"] == 4
    spec = json.loads((model_dir / "estimator_spec.json").read_text(encoding="utf-8"))
    assert spec["condition_schema"] == PROJECTED_NATIVE_CONDITION_SCHEMA
    assert spec["observation_dim"] == 203
    assert spec["condition_dim"] == 3
    assert "condition_projector" in spec

    # Now fine-tune on held-out test cell 22 with budget=10 and evaluate on disjoint 10 rows.
    ft_model_dir = tmp_path / "ft_cell22_model"
    ft_results_dir = tmp_path / "ft_cell22_results"
    ft_report = shared.finetune_endpoint_posterior_on_target_cell(
        base_model_dir=model_dir,
        target_cell_id=22,
        target_dataset=pools_by_cell[22]["dataset"],
        target_condition=pools_by_cell[22]["native_condition"],
        output_model_dir=ft_model_dir,
        output_results_dir=ft_results_dir,
        adapt_budget=10,
        updates=3,
        batch_size=5,
        learning_rate=1e-4,
        weight_anchor=1e-3,
        seed=0,
        device="cpu",
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert ft_report["adapt_example_count"] == 10
    assert ft_report["eval_example_count"] == 10
    assert set(ft_report["adapt_candidate_ids"]).isdisjoint(set(ft_report["eval_candidate_ids"]))
    assert "before_finetuning" in ft_report and "after_finetuning" in ft_report
    assert (ft_model_dir / "estimator.pt").is_file()
    assert (ft_results_dir / "finetune_report.json").is_file()
    with pytest.raises(FileExistsError):
        shared.finetune_endpoint_posterior_on_target_cell(
            base_model_dir=model_dir,
            target_cell_id=22,
            target_dataset=pools_by_cell[22]["dataset"],
            target_condition=pools_by_cell[22]["native_condition"],
            output_model_dir=ft_model_dir,
            output_results_dir=tmp_path / "ft_dup_results",
            adapt_budget=10,
            updates=2,
            batch_size=5,
        )


def test_shared_cli_rejects_ablation_without_explicit_independent_output_dirs():
    with pytest.raises(ValueError, match="independent --model-dir and --output-dir"):
        shared_cli.main([
            "--config", str(PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"),
            "--condition-mode", "svd",
            "--condition-rank", "5",
            "--train",
        ])


def test_shared_whitened_regularized_ablation_and_target_adapt_variants_roundtrip(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from identification_11d.endpoint_condition import extract_endpoint_native_condition
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    base_config = shared.load_shared_config(PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json")
    cli_args = shared_cli.parser().parse_args([
        "--condition-mode", "svd",
        "--condition-rank", "3",
        "--condition-whiten",
        "--weight-decay", "1e-3",
        "--lr-schedule", "cosine",
        "--condition-noise-std", "0.25",
        "--condition-dropout-prob", "0.2",
        "--updates", "4",
        "--seed", "2",
        "--device", "cpu",
        "--batch-size", "32",
        "--train",
        "--model-dir", str(tmp_path / "m"),
        "--output-dir", str(tmp_path / "r"),
    ])
    ablation_config = shared.load_shared_config_dict(
        shared_cli._apply_ablation_overrides(base_config, cli_args)
    )
    assert ablation_config["condition_projection"]["whiten"] is True
    assert ablation_config["training"]["weight_decay"] == pytest.approx(1e-3)
    assert ablation_config["training"]["lr_schedule"] == "cosine"
    assert ablation_config["training"]["condition_noise_std"] == pytest.approx(0.25)
    assert ablation_config["training"]["condition_dropout_prob"] == pytest.approx(0.2)
    assert ablation_config["training"]["seed"] == 2

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    param_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    theta_draws, _ = sample_prior(prior_config, 20, seed=13)
    rng = np.random.default_rng(19)
    pools_by_cell = {}
    for idx, entry in enumerate(ablation_config["cell_endpoints"]):
        cell_id = int(entry["cell_id"])
        base_cond = extract_endpoint_native_condition(_context(cell_id=cell_id, state_offset=float(cell_id) * 0.25))
        vals = base_cond.values.copy()
        vals[10] += float((idx + 1) ** 2) * 0.01
        vals[165] += float(np.sin(idx + 1)) * 1e-4
        ds = SimpleNamespace(
            parameter_names=param_names,
            sampling_coordinates=theta_draws.astype(np.float64),
            observations=rng.normal(0.0, 0.05, size=(20, 100, 2)).astype(np.float32),
            candidate_ids=np.arange(20, dtype=np.int64),
            measured_condition_qv=np.zeros((100, 2), dtype=np.float32),
        )
        pools_by_cell[cell_id] = {
            "cell_id": cell_id,
            "group": entry["group"],
            "status": "completed",
            "actual_attempt_count": 1000,
            "success_count": 20,
            "initialization_semantics": ablation_config["expected_initialization_semantics"],
            "dataset": ds,
            "native_condition": replace(base_cond, values=vals),
        }

    monkeypatch.setattr(shared, "summarize_shared_pool_status", lambda *a, **k: {"status": "pool_metadata_compatible"})
    monkeypatch.setattr(shared, "_read_start_11d_source", lambda _cfg, _entry: {"sampling_coordinates": theta_draws[0].tolist()})
    monkeypatch.setattr(shared, "_load_ready_pool", lambda cell_id, entry, root, checkpoint, **kwargs: pools_by_cell[int(cell_id)])

    roots = {int(ep["cell_id"]): tmp_path / f"cell_{ep['cell_id']}" for ep in ablation_config["cell_endpoints"]}
    ckpts = {int(ep["cell_id"]): tmp_path / f"ckpt_{ep['cell_id']}.json" for ep in ablation_config["cell_endpoints"]}
    prepared = shared.prepare_shared_inputs(ablation_config, dataset_roots=roots, checkpoint_paths=ckpts)
    assert prepared["status"] == "inputs_ready"
    assert prepared["projector"].whiten is True
    train_cond = prepared["groups"]["train"]["x"][:, 200:]
    np.testing.assert_allclose(np.std(train_cond, axis=0, ddof=0), np.ones(3), atol=1e-4)

    model_dir = tmp_path / "m"
    results_dir = tmp_path / "r"
    config_file = tmp_path / "ablation.json"
    config_file.write_text(json.dumps(ablation_config), encoding="utf-8")
    shared.train_and_evaluate_shared(
        prepared,
        ablation_config,
        config_path=config_file,
        model_dir=model_dir,
        output_dir=results_dir,
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    train_rep = json.loads((results_dir / "training_report.json").read_text(encoding="utf-8"))
    assert train_rep["updates"]["weight_decay"] == pytest.approx(1e-3)
    assert train_rep["updates"]["lr_schedule"] == "cosine"
    assert train_rep["updates"]["condition_noise_std"] == pytest.approx(0.25)
    assert train_rep["updates"]["condition_dropout_prob"] == pytest.approx(0.2)
    shared_readme = (model_dir / "README.md").read_text(encoding="utf-8")
    assert "observation_dim=203" in shared_readme
    assert "projected_native_endpoint_v1" in shared_readme
    assert "188D native endpoint condition" not in shared_readme

    # Test selective embedding-only FT with internal early-stopping split
    ft_rep = shared.finetune_endpoint_posterior_on_target_cell(
        base_model_dir=model_dir,
        target_cell_id=22,
        target_dataset=pools_by_cell[22]["dataset"],
        target_condition=pools_by_cell[22]["native_condition"],
        output_model_dir=tmp_path / "ft_emb_m",
        output_results_dir=tmp_path / "ft_emb_r",
        adapt_budget=10,
        updates=6,
        batch_size=4,
        learning_rate=1e-4,
        weight_anchor=1e-3,
        weight_decay=1e-3,
        lr_schedule="cosine",
        adapt_layers="embedding_only",
        internal_val_fraction=0.2,
        early_stopping_eval_interval=2,
        seed=1,
        device="cpu",
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert ft_rep["adapt_mode"] == "finetune"
    assert ft_rep["adapt_layers"] == "embedding_only"
    ft_readme = (tmp_path / "ft_emb_m" / "README.md").read_text(encoding="utf-8")
    assert "adapt_layers=embedding_only" in ft_readme
    assert "cell_22" in ft_readme
    assert ft_rep["adapt_fit_count"] == 8
    assert ft_rep["adapt_internal_val_count"] == 2
    assert set(ft_rep["adapt_fit_candidate_ids"]).isdisjoint(set(ft_rep["adapt_internal_val_candidate_ids"]))
    assert set(ft_rep["adapt_candidate_ids"]).isdisjoint(set(ft_rep["eval_candidate_ids"]))
    assert ft_rep["updates"]["early_stopping"]["enabled"] is True
    assert ft_rep["updates"]["trainable_parameter_count"] < 100000

    # Test from_scratch baseline on the same adapt budget
    fs_rep = shared.finetune_endpoint_posterior_on_target_cell(
        base_model_dir=model_dir,
        target_cell_id=22,
        target_dataset=pools_by_cell[22]["dataset"],
        target_condition=pools_by_cell[22]["native_condition"],
        output_model_dir=tmp_path / "fs_m",
        output_results_dir=tmp_path / "fs_r",
        adapt_budget=10,
        updates=4,
        batch_size=4,
        learning_rate=1e-4,
        adapt_mode="from_scratch",
        seed=1,
        device="cpu",
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert fs_rep["adapt_mode"] == "from_scratch"
    assert (tmp_path / "fs_m" / "estimator.pt").is_file()

    with pytest.raises(ValueError, match="from_scratch"):
        shared.finetune_endpoint_posterior_on_target_cell(
            base_model_dir=model_dir,
            target_cell_id=22,
            target_dataset=pools_by_cell[22]["dataset"],
            target_condition=pools_by_cell[22]["native_condition"],
            output_model_dir=tmp_path / "bad_m",
            output_results_dir=tmp_path / "bad_r",
            adapt_budget=10,
            updates=2,
            batch_size=4,
            adapt_mode="from_scratch",
            weight_anchor=1e-3,
        )


def test_multi_rpt_shared_config_paths_scaler_projector_and_training_roundtrip(monkeypatch, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace

    from identification_11d.endpoint_condition import (
        MULTI_RPT_SOURCE_PHASES,
        extract_endpoint_native_condition,
    )
    from identification_11d.endpoint_training import (
        PROJECTED_NATIVE_CONDITION_SCHEMA,
    )
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    assert shared.parse_cell_paths(["8=/a", "12=/b"], name="--pool") == {
        8: Path("/a"),
        12: Path("/b"),
    }
    assert shared.parse_cell_paths(["8@200=/a", "8@300=/b"], name="--pool") == {
        (8, 200): Path("/a"),
        (8, 300): Path("/b"),
    }

    base_config = shared.load_shared_config(
        PROJECT_ROOT / "configs/joule_mj1_endpoint_sbi_shared.json"
    )
    multi_entries = []
    for base_ep in base_config["cell_endpoints"]:
        for src_rpt, tgt_rpt in ((100, 200), (200, 300), (300, 400)):
            multi_entries.append({
                **base_ep,
                "source_rpt_cycle": src_rpt,
                "target_rpt_cycle": tgt_rpt,
            })

    multi_config = {
        **base_config,
        "experiment": "SBI_endpoint_shared_ablation",
        "scope": {
            **base_config["scope"],
            "target_rpt_cycles": [200, 300, 400],
            "candidate_seed_policy": "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)",
        },
        "cell_endpoints": multi_entries,
        "condition_projection": {"mode": "svd", "rank": 3, "whiten": True},
        "training": {
            **base_config["training"],
            "updates": 4,
            "seed": 0,
            "device": "cpu",
            "training_batch_size": 32,
        },
        "model_artifact_root": str(tmp_path / "multi_model"),
        "results_root": str(tmp_path / "multi_results"),
    }
    loaded_cfg = shared.load_shared_config_dict(multi_config)
    assert len(loaded_cfg["cell_endpoints"]) == 36

    dup_cfg = {**multi_config, "cell_endpoints": [*multi_entries, multi_entries[0]]}
    with pytest.raises(ValueError, match="unique"):
        shared.load_shared_config_dict(dup_cfg)

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    param_names = tuple(item["name"] for item in prior_config["prior"]["parameters"])
    theta_draws, _ = sample_prior(prior_config, 20, seed=7)
    rng = np.random.default_rng(17)

    pools_by_key = {}
    for idx, entry in enumerate(multi_entries):
        cell_id = int(entry["cell_id"])
        rpt_cycle = int(entry["target_rpt_cycle"])
        base_cond = extract_endpoint_native_condition(
            _context(
                cell_id=cell_id,
                rpt_cycle=rpt_cycle,
                state_offset=float(cell_id) * 0.25 + float(rpt_cycle) * 1e-3,
            ),
            allowed_source_phases=MULTI_RPT_SOURCE_PHASES,
        )
        vals = base_cond.values.copy()
        vals[10] += float((idx + 1) ** 2) * 0.005
        vals[165] += float(np.sin(idx + 1)) * 1e-4
        cond = replace(base_cond, values=vals)
        qv = rng.normal(0.0, 0.05, size=(20, 100, 2)).astype(np.float32)
        ds = SimpleNamespace(
            parameter_names=param_names,
            sampling_coordinates=theta_draws.astype(np.float64),
            observations=qv,
            candidate_ids=np.arange(20, dtype=np.int64),
            measured_condition_qv=np.zeros((100, 2), dtype=np.float32),
        )
        pools_by_key[(cell_id, rpt_cycle)] = {
            "cell_id": cell_id,
            "rpt_cycle": rpt_cycle,
            "group": entry["group"],
            "status": "completed",
            "actual_attempt_count": 1000,
            "success_count": 20,
            "initialization_semantics": multi_config["expected_initialization_semantics"],
            "dataset": ds,
            "native_condition": cond,
        }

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

    def load_test_pool(_cell_id, entry, _root, _checkpoint, **_kwargs):
        pool = dict(
            pools_by_key[(int(entry["cell_id"]), int(entry["target_rpt_cycle"]))]
        )
        pool.pop("ocv_v", None)
        return pool

    monkeypatch.setattr(shared, "_load_ready_pool", load_test_pool)

    roots = {
        (int(ep["cell_id"]), int(ep["target_rpt_cycle"])): tmp_path / f"cell_{ep['cell_id']}_rpt{ep['target_rpt_cycle']}"
        for ep in multi_entries
    }
    ckpts = {
        (int(ep["cell_id"]), int(ep["target_rpt_cycle"])): tmp_path / f"ckpt_{ep['cell_id']}_rpt{ep['target_rpt_cycle']}.json"
        for ep in multi_entries
    }
    prepared = shared.prepare_shared_inputs(multi_config, dataset_roots=roots, checkpoint_paths=ckpts)
    assert prepared["status"] == "inputs_ready"
    assert prepared["report"]["expected_endpoint_count"] == 36
    assert prepared["scaler"].allowed_source_phases == MULTI_RPT_SOURCE_PHASES
    assert (22, 300) in prepared["groups"]["test"]["query_inputs"]

    model_dir = tmp_path / "multi_model"
    results_dir = tmp_path / "multi_results"
    config_file = tmp_path / "multi_config.json"
    config_file.write_text(json.dumps(multi_config), encoding="utf-8")
    res = shared.train_and_evaluate_shared(
        prepared,
        multi_config,
        config_path=config_file,
        model_dir=model_dir,
        output_dir=results_dir,
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert res["updates"] == 4
    spec = json.loads((model_dir / "estimator_spec.json").read_text(encoding="utf-8"))
    assert spec["condition_schema"] == PROJECTED_NATIVE_CONDITION_SCHEMA
    assert spec["condition_dim"] == 3
    transformer = shared._condition_transformer_from_spec(spec)
    assert transformer.allowed_source_phases == MULTI_RPT_SOURCE_PHASES
    eval_report = json.loads((results_dir / "evaluation_report.json").read_text(encoding="utf-8"))
    assert "22@300" in eval_report["group_evaluations"]["test"]["by_endpoint"]
    assert "22@300" in eval_report["raw_posterior_domain_by_query_cell"]["test"]

    inferred_300 = shared.infer_endpoint_conditional_11d(
        context=_context(cell_id=22, rpt_cycle=300, state_offset=22.0 * 0.25 + 0.3),
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=model_dir,
        prior_config=prior_config,
        mode="draw",
        draw_count=4,
        draw_index=0,
        seed=13,
        max_sampling_time_s=30.0,
    )
    assert inferred_300["eleven_d_source"] == "conditional_sbi"
    assert inferred_300["eleven_d_mode"] == "draw"
    assert len(inferred_300["sampling_coordinates_11d"]) == 11
    assert inferred_300["parameter_truth_available"] is False
    assert inferred_300["verdict_emitted"] is False

    no_test_config = json.loads(json.dumps(multi_config))
    no_test_config["cell_groups"]["test"] = []
    no_test_config["cell_endpoints"] = [
        entry for entry in no_test_config["cell_endpoints"] if entry["group"] != "test"
    ]
    no_test_config["condition_projection"]["rank"] = 4
    no_test_keys = {
        (int(entry["cell_id"]), int(entry["target_rpt_cycle"]))
        for entry in no_test_config["cell_endpoints"]
    }
    no_test_roots = {key: value for key, value in roots.items() if key in no_test_keys}
    no_test_ckpts = {key: value for key, value in ckpts.items() if key in no_test_keys}
    no_test_prepared = shared.prepare_shared_inputs(
        no_test_config,
        dataset_roots=no_test_roots,
        checkpoint_paths=no_test_ckpts,
    )
    assert no_test_prepared["status"] == "inputs_ready"
    assert no_test_prepared["report"]["test_cell_ids"] == []
    assert no_test_prepared["groups"]["test"]["theta"].shape == (0, 11)
    no_test_index = shared._serialize_pool_index(no_test_prepared)
    json.dumps(no_test_index, allow_nan=False)
    no_test_config_file = tmp_path / "multi_config_no_test.json"
    no_test_config_file.write_text(json.dumps(no_test_config), encoding="utf-8")
    no_test_model = tmp_path / "multi_model_no_test"
    no_test_results = tmp_path / "multi_results_no_test"
    no_test_res = shared.train_and_evaluate_shared(
        no_test_prepared,
        no_test_config,
        config_path=no_test_config_file,
        model_dir=no_test_model,
        output_dir=no_test_results,
        diagnostic_samples=8,
        max_sampling_time_s=30.0,
    )
    assert no_test_res["updates"] == 4
    no_test_evaluation = json.loads(
        (no_test_results / "evaluation_report.json").read_text(encoding="utf-8")
    )
    assert no_test_evaluation["group_evaluations"]["test"]["count"] == 0
    assert no_test_evaluation["raw_posterior_domain_by_query_cell"]["test"] == {}


def test_infer_endpoint_conditional_11d_enforces_phase_and_decodes(tmp_path):
    from identification_11d.endpoint_condition import (
        EndpointConditionUnsupported,
        extract_endpoint_native_condition,
        fit_endpoint_condition_scaler,
    )
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.startpoint_posterior import physical_domain_mask
    from identification_11d.startpoint_prior import sample_prior
    from tests.test_joule_mj1_endpoint_sbi_condition import _context

    prior_cfg = load_prior_config("configs/sbi_0p1c_prior.json")
    valid_draws, _ = sample_prior(prior_cfg, 4, seed=42)
    assert physical_domain_mask(valid_draws, prior_cfg).all()

    cond_a = extract_endpoint_native_condition(_context(cell_id=8, rpt_cycle=200, state_offset=0.1))
    cond_b = extract_endpoint_native_condition(_context(cell_id=21, rpt_cycle=200, state_offset=0.2))
    scaler = fit_endpoint_condition_scaler(
        [cond_a, cond_b],
        training_cell_ids=[8, 21],
        near_constant_std_threshold=1e-10,
    )
    assert scaler.allowed_source_phases is None

    single_model = tmp_path / "single_rpt_model"
    single_model.mkdir(parents=True)
    scaler_dict = scaler.to_dict()
    cond_dim = int(scaler_dict["condition_dimension"])
    spec = {
        "observation_dim": 200 + cond_dim,
        "condition_dim": cond_dim,
        "condition_scaler": scaler_dict,
    }
    (single_model / "estimator_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    # Rejects RPT300 context on a single-RPT200 model with EndpointConditionUnsupported.
    with pytest.raises(EndpointConditionUnsupported):
        shared.infer_endpoint_conditional_11d(
            context=_context(
                cell_id=8,
                rpt_cycle=300,
                phase="rpt300_full_charge_after_soc_pulses",
                state_offset=0.1,
            ),
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            model_dir=single_model,
            prior_config=prior_cfg,
            posterior_loader=lambda *a, **k: object(),
            draw_sampler=lambda *a, **k: (valid_draws, {"status": "bounded_rejection_complete"}),
        )

    # Rejects bounded rejection failure without fabricating fallback coordinates.
    with pytest.raises(RuntimeError, match="bounded sampling failed"):
        shared.infer_endpoint_conditional_11d(
            context=_context(cell_id=8, rpt_cycle=200, state_offset=0.1),
            observation_qv=np.zeros((100, 2), dtype=np.float32),
            model_dir=single_model,
            prior_config=prior_cfg,
            posterior_loader=lambda *a, **k: object(),
            draw_sampler=lambda *a, **k: (np.empty((0, 11)), {"status": "bounded_rejection_failed"}),
        )
    out = shared.infer_endpoint_conditional_11d(
        context=_context(cell_id=8, rpt_cycle=200, state_offset=0.1),
        observation_qv=np.zeros((100, 2), dtype=np.float32),
        model_dir=single_model,
        prior_config=prior_cfg,
        mode="draw",
        draw_count=4,
        draw_index=1,
        posterior_loader=lambda *a, **k: object(),
        draw_sampler=lambda *a, **k: (valid_draws, {"status": "bounded_rejection_complete"}),
    )
    assert out["eleven_d_source"] == "conditional_sbi"
    assert out["sampling_coordinates_11d"] == pytest.approx(valid_draws[1].tolist())
    assert len(out["physical_values"]) == 11


def test_endpoint_pool_prior_mode_returns_the_fixed_registered_candidate_count():
    from data_processing.mj1_raw_qv import load_config
    from scripts import joule_mj1_endpoint_pool_shard as pool_shard
    from identification_11d.startpoint_prior import domain_diagnostics

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    mode, tiers = pool_shard._sampling_mode_and_tiers(
        {"sampling_mode": "prior"}, {"candidate_count": 8}
    )
    candidates, report = pool_shard.generate_mixture_candidates(
        prior_config=prior_config,
        candidate_count=8,
        prior_seed=321,
        tiers=tiers,
        sampling_mode=mode,
    )

    assert len(candidates) == 8
    assert [candidate.candidate_id for candidate in candidates] == list(range(8))
    assert all(candidate.proposal_component_id is None for candidate in candidates)
    coordinates = np.asarray(
        [candidate.sampling_coordinates_11d for candidate in candidates],
        dtype=np.float64,
    )
    assert domain_diagnostics(coordinates, prior_config)["valid"].all()
    assert report["seed"] == 321
    assert report["requested_count"] == 8
    assert report["solver_success_conditioned"] is False


def test_shared_sampling_summary_accepts_fixed_prior_pool_contract(tmp_path):
    seven_d = [-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0]
    candidate_spec = {
        "cell_id": 9,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "protocol_code": "M",
        "protocol_history": "DMMHH",
        "candidate_role": "native_checkpoint_preserved",
        "draw_index": 0,
        "initial_11d_source": "rpt100_anchored_uniform_native",
        "theta_log10": seven_d,
    }
    spec_path = tmp_path / "candidate_spec.json"
    spec_path.write_text(json.dumps(candidate_spec), encoding="utf-8")
    entry = {
        "cell_id": 9,
        "group": "train",
        "start_rpt_cycle": 100,
        "target_rpt_cycle": 200,
        "source_7d_spec_path": spec_path.as_posix(),
    }
    config = {
        "experiment": "SBI_endpoint_shared_ablation",
        "scope": {
            "candidate_seed_base": 1000,
            "candidate_seed_policy": "1000 + cell_id + 100000 * (target_rpt_cycle // 100 - 2)",
        },
    }
    summary = {
        "status": "completed",
        "sampling_mode": "prior",
        "candidate_count_requested": 128,
        "candidate_count_generated": 128,
        "prior_report": {
            "seed": 1009,
            "requested_count": 128,
            "solver_success_conditioned": False,
        },
        "candidate_spec": candidate_spec,
    }

    result = shared._check_sampling_summary(
        summary,
        entry,
        expected_attempts=128,
        seed_base=1000,
        config=config,
    )

    assert result["sampling_mode"] == "prior"
    assert result["prior_seed"] == 1009
    assert result["candidate_count_generated"] == 128


def test_stage_a_runtime_payload_has_balanced_zero_test_cohort_and_fixed_attempts(tmp_path):
    from collections import Counter
    from scripts import joule_mj1_endpoint_pool_shard as pool_shard

    train_histories = {
        9: "DMMHH", 10: "DMDMM", 13: "DMDDM", 36: "DDMHH",
        48: "DDHMH", 50: "DDHDD", 55: "DHMMM", 69: "DHDDH", 80: "DHHHD",
    }
    validation_histories = {14: "DMDDD", 29: "DDMMD", 79: "DHHHM"}
    other_histories = {
        7: "DMMHM", 38: "DDDMD", 12: "DMDMH",
        26: "DMHHD", 5: "DMMDD", 30: "DDMMH",
    }
    seven_d = [-17.54, -4.522879, -7.0, -10.0, -17.525828, -8.4, -25.0]
    roster = [
        {"cell_id": cell_id, "protocol_history": history}
        for cell_id, history in {
            **train_histories,
            **validation_histories,
            **other_histories,
        }.items()
    ]
    stage_root = tmp_path / "source"
    stage_root.mkdir()
    source_manifest_path = stage_root / "manifest.json"
    source_manifest_path.write_text(
        json.dumps({
            "status": "prepared",
            "attempt_id": "stage_a_cccv_18cells",
            "data_root": str(tmp_path / "data"),
            "results_root": str(tmp_path / "results"),
            "seven_d_log10_order": [
                "D_SEI", "V_SEI", "gamma0", "k_plating", "beta_p", "beta_n", "k_cr"
            ],
            "seven_d_log10_values": seven_d,
            "mechanics_identity": {
                "mode": "gr_siox_garrick2024_sturm2019",
                "volume_curve": "gr_siox_garrick2024_sturm2019",
                "lam_mode": "stress-driven",
            },
            "cell_roster": roster,
            "sealed_test_cell_ids": [22, 43, 66],
        }),
        encoding="utf-8",
    )
    selected_ids = set(train_histories) | set(validation_histories)
    for cell_id in selected_ids:
        state_dir = stage_root / f"cell_{cell_id}" / "rpt_100"
        state_dir.mkdir(parents=True)
        (state_dir / "rpt100_effective_state.json").write_text(
            json.dumps({
                "sampling_coordinates_11d": [
                    -13.3, -12.3, -5.0, -5.0, 2.0, 1.2, -3.0,
                    0.55, 0.55, 0.85, 0.2,
                ],
                "seven_d_log10_values": seven_d,
            }),
            encoding="utf-8",
        )

    output_dir = tmp_path / "conditional_11d"
    prepared = pool_shard.prepare_stage_a(
        source_manifest_path=source_manifest_path,
        output_dir=output_dir,
    )
    pool_manifest = json.loads((output_dir / "pool_manifest.json").read_text(encoding="utf-8"))
    shared_config = shared.load_shared_config(output_dir / "shared_config.json")
    candidate_specs = list((output_dir / "candidate_specs").glob("*.json"))
    shared.load_shared_config_dict(shared_config)
    source_11d = shared._read_start_11d_source(
        shared_config, shared_config["cell_endpoints"][0]
    )

    assert pool_manifest["endpoint_count"] == 36
    assert pool_manifest["candidate_attempt_count"] == 4608
    assert pool_manifest["num_shards"] == 2
    assert pool_manifest["sampling_mode"] == "prior"
    assert pool_manifest["use_frozen_composite_mechanics"] is True
    assert pool_manifest["cell_groups"]["test"] == []
    assert pool_manifest["split_audit"]["overlap_count"] == 0
    assert prepared["candidate_spec_count"] == 36
    assert len(candidate_specs) == 36
    assert shared_config["cell_groups"]["test"] == []
    assert shared_config["scope"]["attempts_per_endpoint"] == 128
    assert shared_config["source_contracts"]["source_11d_anchor_manifest"] == str(
        source_manifest_path.resolve()
    )
    assert source_11d["role"] == "rpt100_anchored_uniform_native"
    assert source_11d["path"] == str(source_manifest_path.resolve())
    for group_name, per_code in (("train", 3), ("validation", 1)):
        for target_rpt in (200, 300, 400):
            codes = Counter(
                entry["protocol_code"]
                for entry in pool_manifest["endpoints"]
                if entry["group"] == group_name and entry["target_rpt_cycle"] == target_rpt
            )
            assert codes == Counter({"M": per_code, "D": per_code, "H": per_code})
    for entry in pool_manifest["endpoints"]:
        assert entry["prior_seed"] == (
            1000 + entry["cell_id"] + 100000 * (entry["target_rpt_cycle"] // 100 - 2)
        )
    run_script = (output_dir / "slurm/run_shards.sbatch").read_text(encoding="utf-8")
    train_script = (output_dir / "slurm/train_shared.sbatch").read_text(encoding="utf-8")
    submit_script = (output_dir / "slurm/submit_chain.sh").read_text(encoding="utf-8")
    assert "#SBATCH --array=0-71%64" in run_script
    assert "export OMP_NUM_THREADS=1" in run_script
    assert train_script.count("--native-checkpoint") == 36
    assert (
        "--data-root" in train_script
        and "--condition-rank 4" in train_script
        and "condition-whiten" in train_script
    )
    assert "--device cuda" in train_script
    assert "56334" in submit_script
