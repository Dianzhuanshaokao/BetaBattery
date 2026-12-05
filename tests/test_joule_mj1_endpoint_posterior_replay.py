from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _load_replay_module():
    path = Path(__file__).resolve().parents[1] / "scripts/joule_mj1_endpoint_posterior_replay.py"
    spec = importlib.util.spec_from_file_location("endpoint_posterior_replay", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_compute_qv_replay_metrics_and_attempt_summary():
    mod = _load_replay_module()
    measured = np.zeros((100, 2), dtype=np.float32)
    measured[:, 0] = np.linspace(0.0, 0.9, 100)
    measured[:, 1] = np.linspace(1.0, 0.0, 100)

    exact = mod.compute_qv_replay_metrics(measured, measured)
    assert exact["voltage_rmse_v"] == pytest.approx(0.0)
    assert exact["encoded_qv_rmse"] == pytest.approx(0.0)
    assert exact["abs_end_capacity_error_ah"] == pytest.approx(0.0)

    shifted = measured.copy()
    shifted[:, 1] += 0.1 / 1.7  # +0.1 V shift across all points
    shifted[-1, 0] += 0.35 / 3.5  # +0.35 Ah endpoint shift
    m_shift = mod.compute_qv_replay_metrics(shifted, measured)
    assert m_shift["voltage_rmse_v"] == pytest.approx(0.1, abs=1e-6)
    assert m_shift["voltage_rmse_mv"] == pytest.approx(100.0, abs=1e-3)
    assert m_shift["end_capacity_error_ah"] == pytest.approx(0.35, abs=1e-6)

    attempts = [
        {"draw_index": 0, "status": "completed", "metrics": m_shift},
        {"draw_index": 1, "status": "state_mapping_failed", "error": "oob"},
        {"draw_index": 2, "status": "forward_failed", "error": "solver"},
    ]
    summary = mod.summarize_replay_attempts(attempts, requested_count=3)
    assert summary["requested_draw_count"] == 3
    assert summary["completed_count"] == 1
    assert summary["state_mapping_failed_count"] == 1
    assert summary["forward_failed_count"] == 1
    assert summary["completion_rate"] == pytest.approx(1.0 / 3.0)
    assert summary["voltage_rmse_mv"]["mean"] == pytest.approx(100.0, abs=1e-3)


def test_resolve_cell_entry_and_existing_summary_guard(tmp_path):
    mod = _load_replay_module()
    root = Path(__file__).resolve().parents[1]
    shared_cfg = mod._load_json(root / "configs/joule_mj1_endpoint_sbi_shared.json")
    entry = mod._resolve_cell_entry(shared_cfg, 12)
    assert int(entry["cell_id"]) == 12
    assert entry["group"] == "validation"

    with pytest.raises(ValueError, match="not found"):
        mod._resolve_cell_entry(shared_cfg, 999999)

    out_dir = tmp_path / "existing_replay"
    out_dir.mkdir(parents=True)
    (out_dir / "replay_summary.json").write_text("{}", encoding="utf-8")
    args = mod.parser().parse_args([
        "--model-dir", str(tmp_path),
        "--cell-id", "12",
        "--output-dir", str(out_dir),
    ])
    with pytest.raises(FileExistsError, match="refusing existing replay summary"):
        mod.run_replay(args)


def test_run_replay_accepts_encoded_observed_qv_with_stubbed_p2d(tmp_path, monkeypatch):
    import torch
    import identification_11d.endpoint_condition as cond_mod
    import identification_11d.endpoint_dataset as ds_mod
    import identification_11d.endpoint_evaluation as eval_mod
    import identification_11d.endpoint_runner as runner_mod
    import identification_11d.endpoint_shared as shared_mod
    import identification_11d.endpoint_train as train_mod
    import identification_7d.fixed_parameters as fp_mod
    import cccv_simulation.endpoint_state as state_mod
    import cccv_simulation.wetted_domain_forward as fwd_mod

    mod = _load_replay_module()
    root = Path(__file__).resolve().parents[1]
    prior_cfg = mod._load_json(root / "configs/sbi_0p1c_prior.json")

    # Minimal 202D (200D Q-V + 2D condition) estimator spec & checkpoint
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    base_spec = train_mod.load_registered_training_recipe(root / "configs/sbi_0p1c_posterior.json")["flow"]
    spec = train_mod.build_endpoint_estimator_spec(
        base_spec,
        prior_config=prior_cfg,
        condition_dim=2,
        condition_feature_names=("c0", "c1"),
        condition_feature_units=("1", "1"),
        condition_blocks=({"name": "b0", "start": 0, "stop": 2},),
    )
    net = train_mod.build_endpoint_estimator(spec, device="cpu")
    torch.save(net.state_dict(), model_dir / "estimator.pt")
    (model_dir / "estimator_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    # Fake encoded (100, 2) float32 measured observation (Q/3.5, (V-2.5)/1.7)
    measured = np.zeros((100, 2), dtype=np.float32)
    measured[:, 0] = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    measured[:, 1] = np.linspace(1.0, 0.0, 100, dtype=np.float32)
    sample_coord = tuple(0.5 * (b["low"] + b["high"]) for b in prior_cfg["prior"]["parameters"])

    cand_spec_path = tmp_path / "cand_spec.json"
    cand_spec_path.write_text(json.dumps({
        "candidate_id": 0,
        "cell_id": 12,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "theta_log10": [-18.0, -4.3, -7.0, -10.0, -17.5, -8.5, -24.0],
        "candidate_role": "posterior_validation_draw",
        "protocol_history": "DM",
        "protocol_code": "M",
    }), encoding="utf-8")
    shared_cfg_path = tmp_path / "shared_cfg.json"
    shared_cfg_path.write_text(json.dumps({
        "cell_endpoints": [{"cell_id": 12, "source_7d_spec_path": str(cand_spec_path)}]
    }), encoding="utf-8")

    fake_ckpt = SimpleNamespace(
        cell_id=12,
        rpt_cycle=200,
        source_phase="full_charge",
        boundary=SimpleNamespace(accessible_fraction=1.0),
        pending_handoff={"tag": "handoff"},
        mechanical_lam_increment_mol=0.0,
    )
    class _FakeContext(state_mod.NativeEndpointContext):
        pass

    fake_ctx = object.__new__(_FakeContext)
    object.__setattr__(fake_ctx, "cell_id", 12)
    object.__setattr__(fake_ctx, "rpt_cycle", 200)
    object.__setattr__(fake_ctx, "source_phase", "full_charge")

    monkeypatch.setattr(
        shared_mod,
        "_condition_transformer_from_spec",
        lambda _spec: SimpleNamespace(transform=lambda _c: np.zeros(2, dtype=np.float32)),
    )
    monkeypatch.setattr(state_mod, "load_endpoint_checkpoint", lambda _p: fake_ckpt)
    monkeypatch.setattr(state_mod.NativeEndpointContext, "from_rpt_checkpoint", lambda _c: fake_ctx)
    monkeypatch.setattr(cond_mod, "extract_endpoint_native_condition", lambda _c: {"c0": 0.0, "c1": 0.0})
    monkeypatch.setattr(ds_mod, "load_endpoint_sbi_dataset", lambda _p: SimpleNamespace(measured_condition_qv=measured))
    monkeypatch.setattr(
        eval_mod,
        "bounded_posterior_draws",
        lambda _p, _x, count, seed, max_time_s: (
            np.asarray([sample_coord] * count, dtype=np.float32),
            {"status": "bounded_rejection_complete", "proposal_region_valid_fraction": 1.0},
        ),
    )

    fake_validation = SimpleNamespace(
        _hidden_inputs=lambda eff, data_dir, results_dir: {
            "reference": {},
            "solver_factory": lambda: "solver",
            "solver_config": {
                "max_step_duration": 3600.0,
                "var_pts": {"x_n": 5},
            },
            "domain": {
                "amount_tolerance_mol": 2e-9,
                "volume_tolerance_m3": 1e-11,
                "ec_partial_molar_volume_m3_mol": 6.667e-5,
            },
        },
        _validate_endpoint_checkpoint_metadata=lambda _p, expected_cell_id, expected_rpt_cycle: {
            "cell_id": expected_cell_id,
            "rpt_cycle": expected_rpt_cycle,
        },
        _validate_endpoint_checkpoint_context=lambda _c, _m: None,
        _interval_candidate=lambda eff, hidden, seven_d, seven_d_role: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9}
        ),
    )
    monkeypatch.setattr(
        mod,
        "_load_dataset_script_module",
        lambda: SimpleNamespace(
            _load_validation_module=lambda: fake_validation,
            _endpoint_candidate_inputs=lambda val, ddir, cs, ctx, cm: (
                measured.copy(),
                tuple(cs["theta_log10"]),
                cs["candidate_role"],
                200,
            ),
        ),
    )
    monkeypatch.setattr(
        fp_mod,
        "build_endpoint_fixed_parameter_candidate",
        lambda **kwargs: SimpleNamespace(parameter_values=dict(kwargs["source_parameter_values"])),
    )
    monkeypatch.setattr(fwd_mod, "JouleMj1WettedDomainForward", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(ds_mod, "build_endpoint_corrected_state", lambda req, **kwargs: {"state": "corrected"})
    monkeypatch.setattr(ds_mod, "EndpointRPTRunnerRequest", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(
        runner_mod,
        "run_endpoint_rpt200_0p1c_batch",
        lambda *args, **kwargs: {"status": "completed", "step_results": ["step0"]},
    )
    monkeypatch.setattr(ds_mod, "_encode_model_observation", lambda steps, cfg: (measured.copy(), {"steps": 1}))

    out_dir = tmp_path / "replay_out"
    args = mod.parser().parse_args([
        "--model-dir", str(model_dir),
        "--cell-id", "12",
        "--output-dir", str(out_dir),
        "--shared-config", str(shared_cfg_path),
        "--pool-dir", str(tmp_path),
        "--checkpoint", str(cand_spec_path),
        "--draw-count", "1",
    ])
    rc = mod.run_replay(args)
    assert rc == 0
    payload = json.loads((out_dir / "replay_summary.json").read_text(encoding="utf-8"))
    assert payload["summary"]["completed_count"] == 1
    assert payload["summary"]["voltage_rmse_mv"]["mean"] == pytest.approx(0.0, abs=1e-5)


def test_run_replay_supports_rpt300_with_multi_rpt_transformer_phases(tmp_path, monkeypatch):
    import torch
    import identification_11d.endpoint_condition as cond_mod
    import identification_11d.endpoint_dataset as ds_mod
    import identification_11d.endpoint_evaluation as eval_mod
    import identification_11d.endpoint_runner as runner_mod
    import identification_11d.endpoint_shared as shared_mod
    import identification_11d.endpoint_train as train_mod
    import identification_7d.fixed_parameters as fp_mod
    import cccv_simulation.endpoint_state as state_mod
    import cccv_simulation.wetted_domain_forward as fwd_mod

    mod = _load_replay_module()
    root = Path(__file__).resolve().parents[1]
    prior_cfg = mod._load_json(root / "configs/sbi_0p1c_prior.json")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    base_spec = train_mod.load_registered_training_recipe(root / "configs/sbi_0p1c_posterior.json")["flow"]
    spec = train_mod.build_endpoint_estimator_spec(
        base_spec,
        prior_config=prior_cfg,
        condition_dim=2,
        condition_feature_names=("c0", "c1"),
        condition_feature_units=("1", "1"),
        condition_blocks=({"name": "b0", "start": 0, "stop": 2},),
    )
    net = train_mod.build_endpoint_estimator(spec, device="cpu")
    torch.save(net.state_dict(), model_dir / "estimator.pt")
    (model_dir / "estimator_spec.json").write_text(json.dumps(spec), encoding="utf-8")

    measured = np.zeros((100, 2), dtype=np.float32)
    measured[:, 0] = np.linspace(0.0, 0.85, 100, dtype=np.float32)
    measured[:, 1] = np.linspace(1.0, 0.0, 100, dtype=np.float32)
    sample_coord = tuple(0.5 * (b["low"] + b["high"]) for b in prior_cfg["prior"]["parameters"])

    cand_spec_path = tmp_path / "cand_spec_300.json"
    cand_spec_path.write_text(json.dumps({
        "candidate_id": 0,
        "cell_id": 12,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "theta_log10": [-18.0, -4.3, -7.0, -10.0, -17.5, -8.5, -24.0],
        "candidate_role": "posterior_validation_draw",
        "protocol_history": "DM",
        "protocol_code": "M",
    }), encoding="utf-8")
    shared_cfg_path = tmp_path / "multi_cfg.json"
    shared_cfg_path.write_text(json.dumps({
        "cell_endpoints": [
            {"cell_id": 12, "target_rpt_cycle": 200, "group": "validation", "source_7d_spec_path": str(tmp_path / "c200.json")},
            {"cell_id": 12, "target_rpt_cycle": 300, "group": "validation", "source_7d_spec_path": str(cand_spec_path)},
        ]
    }), encoding="utf-8")

    assert mod._resolve_cell_entry(mod._load_json(shared_cfg_path), 12, rpt_cycle=300)["target_rpt_cycle"] == 300

    class _FakeContext(state_mod.NativeEndpointContext):
        pass

    fake_ctx = object.__new__(_FakeContext)
    object.__setattr__(fake_ctx, "cell_id", 12)
    object.__setattr__(fake_ctx, "rpt_cycle", 300)
    object.__setattr__(fake_ctx, "source_phase", "rpt300_full_charge_after_soc_pulses")

    seen: dict[str, object] = {}
    multi_phases = ("rpt200_full_charge_after_soc_pulses", "rpt300_full_charge_after_soc_pulses")
    monkeypatch.setattr(
        shared_mod,
        "_condition_transformer_from_spec",
        lambda _spec: SimpleNamespace(
            allowed_source_phases=multi_phases,
            transform=lambda _c: np.zeros(2, dtype=np.float32),
        ),
    )
    monkeypatch.setattr(state_mod, "load_endpoint_checkpoint", lambda _p: SimpleNamespace(
        cell_id=12, rpt_cycle=300, boundary=SimpleNamespace(accessible_fraction=1.0),
        pending_handoff={"tag": "handoff"}, mechanical_lam_increment_mol=0.0,
    ))
    monkeypatch.setattr(state_mod.NativeEndpointContext, "from_rpt_checkpoint", lambda _c: fake_ctx)

    def _fake_extract(ctx, *, allowed_source_phases=None):
        seen["allowed_source_phases"] = allowed_source_phases
        return {"c0": 0.0, "c1": 0.0}

    monkeypatch.setattr(cond_mod, "extract_endpoint_native_condition", _fake_extract)
    monkeypatch.setattr(ds_mod, "load_endpoint_sbi_dataset", lambda _p: SimpleNamespace(measured_condition_qv=measured))
    monkeypatch.setattr(
        eval_mod,
        "bounded_posterior_draws",
        lambda _p, _x, count, seed, max_time_s: (
            np.asarray([sample_coord] * count, dtype=np.float32),
            {"status": "bounded_rejection_complete", "proposal_region_valid_fraction": 1.0},
        ),
    )
    fake_validation = SimpleNamespace(
        _hidden_inputs=lambda eff, data_dir, results_dir: {
            "reference": {},
            "solver_factory": lambda: "solver",
            "solver_config": {"max_step_duration": 3600.0, "var_pts": {"x_n": 5}},
            "domain": {"amount_tolerance_mol": 2e-9, "volume_tolerance_m3": 1e-11, "ec_partial_molar_volume_m3_mol": 6.667e-5},
        },
        _validate_endpoint_checkpoint_metadata=lambda _p, expected_cell_id, expected_rpt_cycle: seen.update({
            "expected_rpt_cycle": expected_rpt_cycle,
        }) or {"cell_id": expected_cell_id, "rpt_cycle": expected_rpt_cycle},
        _validate_endpoint_checkpoint_context=lambda _c, _m: None,
        _interval_candidate=lambda eff, hidden, seven_d, seven_d_role: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 5e-9}
        ),
    )
    monkeypatch.setattr(
        mod,
        "_load_dataset_script_module",
        lambda: SimpleNamespace(
            _load_validation_module=lambda: fake_validation,
            _endpoint_candidate_inputs=lambda val, ddir, cs, ctx, cm: (
                measured.copy(), tuple(cs["theta_log10"]), cs["candidate_role"], 300,
            ),
        ),
    )
    monkeypatch.setattr(fp_mod, "build_endpoint_fixed_parameter_candidate", lambda **k: SimpleNamespace(parameter_values=dict(k["source_parameter_values"])))
    monkeypatch.setattr(fwd_mod, "JouleMj1WettedDomainForward", lambda **k: SimpleNamespace(**k))
    monkeypatch.setattr(ds_mod, "build_endpoint_corrected_state", lambda req, **k: {"state": "corrected"})
    monkeypatch.setattr(ds_mod, "EndpointRPTRunnerRequest", lambda **k: SimpleNamespace(**k))
    monkeypatch.setattr(runner_mod, "run_endpoint_rpt200_0p1c_batch", lambda *a, **k: {"status": "completed", "step_results": ["step0"]})
    monkeypatch.setattr(ds_mod, "_encode_model_observation", lambda steps, cfg: (measured.copy(), {"steps": 1}))

    out_dir = tmp_path / "replay_300"
    args = mod.parser().parse_args([
        "--model-dir", str(model_dir),
        "--cell-id", "12",
        "--rpt-cycle", "300",
        "--output-dir", str(out_dir),
        "--shared-config", str(shared_cfg_path),
        "--pool-dir", str(tmp_path),
        "--checkpoint", str(cand_spec_path),
        "--draw-count", "1",
    ])
    assert mod.run_replay(args) == 0
    assert seen["allowed_source_phases"] == multi_phases
    assert seen["expected_rpt_cycle"] == 300
    payload = json.loads((out_dir / "replay_summary.json").read_text(encoding="utf-8"))
    assert payload["rpt_cycle"] == 300
