"""Unit and workflow tests for generic adjacent-RPT 7D+MSCC continuation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _module():
    import degradation.joule_mj1_adjacent_rpt_mscc as module

    return module


def _cli_module():
    path = ROOT / "scripts/joule_mj1_adjacent_rpt_mscc.py"
    spec = importlib.util.spec_from_file_location("joule_mj1_adjacent_rpt_mscc_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_adjacent_rpt_pair_accepts_200_300_400_and_rejects_invalid():
    module = _module()

    assert module.validate_adjacent_rpt_pair(8, 200, 300) == (8, 200, 300)
    assert module.validate_adjacent_rpt_pair(1, 300, 400) == (1, 300, 400)
    assert module.validate_adjacent_rpt_pair(77, 400, 500) == (77, 400, 500)

    with pytest.raises(ValueError, match="RPT100"):
        module.validate_adjacent_rpt_pair(8, 100, 200)
    with pytest.raises(ValueError, match="adjacent"):
        module.validate_adjacent_rpt_pair(8, 200, 400)
    with pytest.raises(ValueError, match="cell_id"):
        module.validate_adjacent_rpt_pair(0, 200, 300)
    with pytest.raises(ValueError, match="cell_id"):
        module.validate_adjacent_rpt_pair(True, 200, 300)


def test_expand_action_schedule_repeats_single_action_and_enforces_bounds():
    module = _module()

    repeated = module.expand_action_schedule(
        action=(1.5, 1.0, 0.75, 0.5),
        cycles=100,
    )
    assert len(repeated) == 100
    assert repeated[0] == (1.5, 1.0, 0.75, 0.5)
    assert repeated[-1] == (1.5, 1.0, 0.75, 0.5)

    explicit = module.expand_action_schedule(
        action_schedule=((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0)),
    )
    assert explicit == ((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0))

    with pytest.raises(ValueError):
        module.expand_action_schedule(action=(2.5, 1.0, 0.75, 0.5), cycles=10)
    with pytest.raises(ValueError):
        module.expand_action_schedule(
            action=(1.5, 1.0, 0.75, 0.5),
            action_schedule=((1.0, 1.0, 1.0, 1.0),),
        )


def test_resolve_endpoint_checkpoint_path_supports_shared_and_cell1_and_errors_when_missing(
    tmp_path,
):
    module = _module()
    results_dir = tmp_path / "results"

    cell8_ckpt = (
        results_dir
        / "MSCC/endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
    cell8_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cell8_ckpt.write_text("{}", encoding="utf-8")

    cell1_ckpt = (
        results_dir
        / "MSCC/endpoint_rpt200_interval_mean/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
    cell1_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cell1_ckpt.write_text("{}", encoding="utf-8")

    assert (
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir, cell_id=8, start_rpt_cycle=200
        )
        == cell8_ckpt.resolve()
    )
    assert (
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir, cell_id=1, start_rpt_cycle=200
        )
        == cell1_ckpt.resolve()
    )
    with pytest.raises(FileNotFoundError, match="cell 9"):
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir, cell_id=9, start_rpt_cycle=200
        )
    with pytest.raises(FileNotFoundError, match="RPT300"):
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir, cell_id=8, start_rpt_cycle=300
        )

    explicit = tmp_path / "custom_rpt300_ckpt.json"
    explicit.write_text("{}", encoding="utf-8")
    assert (
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir,
            cell_id=8,
            start_rpt_cycle=300,
            checkpoint_path=explicit,
        )
        == explicit.resolve()
    )


def test_load_interval_metadata_and_feature_reads_cached_and_falls_back_cleanly(tmp_path):
    module = _module()
    results_dir = tmp_path / "results"
    data_dir = tmp_path / "data"
    posterior_dir = results_dir / "7D/posterior"
    (posterior_dir / "queries").mkdir(parents=True, exist_ok=True)

    index_path = results_dir / "interval_index.json"
    index_payload = {
        "intervals": [
            {
                "cell_id": 8,
                "start_rpt_cycle": 200,
                "end_rpt_cycle": 300,
                "status": "ready",
                "split": "development",
                "protocol_code": "M",
                "protocol_history": "DMMHD",
                "initial_11d": {"sampling_coordinates": [float(i) for i in range(11)]},
                "start_observation": {
                    "observation_path": "cell_8/rpt_200/observation_qv.npy",
                    "capacity_ah": 3.22,
                },
                "observed_end_observation": {
                    "observation_path": "cell_8/rpt_300/observation_qv.npy",
                    "capacity_ah": 3.12,
                },
                "protocol": {"protocol_code": "M"},
            }
        ]
    }
    index_path.write_text(json.dumps(index_payload), encoding="utf-8")

    expected_feat = np.linspace(-1.0, 1.0, 433, dtype=np.float32)
    np.save(posterior_dir / "queries/features.npy", expected_feat[None, :])
    (posterior_dir / "queries/query_manifest.json").write_text(
        json.dumps(
            {
                "row_order": [
                    {
                        "cell_id": 8,
                        "start_rpt_cycle": 200,
                        "end_rpt_cycle": 300,
                        "query_row": 0,
                        "protocol_code": "M",
                        "protocol_history": "DMMHD",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    cached = module.load_interval_metadata_and_feature(
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        query_dir=posterior_dir,
        interval_index_path=index_path,
        data_dir=data_dir,
        results_dir=results_dir,
    )
    assert cached["feature_source"] == "cached_query_features"
    assert cached["protocol_history"] == "DMMHD"
    np.testing.assert_allclose(cached["feature"], expected_feat)

    # Remove cached query dir and verify clean on-the-fly encoder path.
    (posterior_dir / "queries/features.npy").unlink()
    (posterior_dir / "queries/query_manifest.json").unlink()
    obs_root = data_dir / "LG_MJ1/observations"
    for rpt in (200, 300):
        p = obs_root / f"cell_8/rpt_{rpt}/observation_qv.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, np.zeros((100, 2), dtype=np.float32))
    fallback_feat = np.full(433, 0.25, dtype=np.float32)

    computed = module.load_interval_metadata_and_feature(
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        query_dir=posterior_dir,
        interval_index_path=index_path,
        data_dir=data_dir,
        results_dir=results_dir,
        feature_encoder=lambda **kwargs: fallback_feat,
        end_11d_loader=lambda **kwargs: np.zeros(11, dtype=np.float64),
    )
    assert computed["feature_source"] == "encoded_interval_features_on_the_fly"
    np.testing.assert_allclose(computed["feature"], fallback_feat)


def test_infer_adjacent_rpt_seven_d_supports_posterior_mean_and_draw_with_seed(tmp_path):
    module = _module()
    feat = np.zeros(433, dtype=np.float32)
    samples = np.array(
        [
            [-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0],
            [-18.2, -4.3, -6.7, -9.9, -14.0, -9.8, -23.1],
        ],
        dtype=np.float64,
    )
    mean_vec = samples.mean(axis=0)

    def fake_loader(path, *, device="cpu", prior_generator=None):
        return ("posterior", str(path), device)

    def fake_predictor(posterior, x, *, num_samples):
        assert num_samples == 100
        return {
            "samples": samples,
            "posterior_mean": mean_vec,
            "posterior_mean_role": "diagnostic_summary_only",
            "parameter_coordinates": "log10",
        }

    res_mean = module.infer_adjacent_rpt_seven_d(
        feature=feat,
        posterior_dir=tmp_path,
        seven_d_mode="posterior_mean",
        num_samples=100,
        seed=1106,
        posterior_loader=fake_loader,
        predictor=fake_predictor,
    )
    assert res_mean["seven_d_role"] == "interval_posterior_mean"
    assert res_mean["posterior_mean_role"] == "diagnostic_summary_only"
    assert res_mean["seven_d_log10"] == pytest.approx(mean_vec.tolist())
    assert res_mean["parameter_truth_available"] is False
    assert res_mean["verdict_emitted"] is False

    res_draw = module.infer_adjacent_rpt_seven_d(
        feature=feat,
        posterior_dir=tmp_path,
        seven_d_mode="draw",
        num_samples=100,
        seed=1106,
        draw_index=1,
        posterior_loader=fake_loader,
        predictor=fake_predictor,
    )
    assert res_draw["seven_d_role"] == "posterior_validation_draw"
    assert res_draw["posterior_mean_role"] is None
    assert res_draw["seven_d_log10"] == pytest.approx(samples[1].tolist())


def test_infer_adjacent_rpt_seven_d_handles_batched_predict_interval_posterior_output(tmp_path):
    module = _module()
    feat = np.zeros(433, dtype=np.float32)
    samples = np.array(
        [
            [
                [-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0],
                [-18.2, -4.3, -6.7, -9.9, -14.0, -9.8, -23.1],
            ]
        ],
        dtype=np.float64,
    )
    mean_vec = samples.mean(axis=1)

    res = module.infer_adjacent_rpt_seven_d(
        feature=feat,
        posterior_dir=tmp_path,
        seven_d_mode="posterior_mean",
        num_samples=2,
        seed=1106,
        posterior_loader=lambda path, *, device="cpu", prior_generator=None: ("p",),
        predictor=lambda posterior, x, *, num_samples: {
            "samples": samples,
            "posterior_mean": mean_vec,
            "posterior_mean_role": "diagnostic_summary_only",
            "parameter_coordinates": "log10",
        },
    )
    assert res["accepted_sample_count"] == 2
    assert res["seven_d_log10"] == pytest.approx(mean_vec[0].tolist())


def test_validate_checkpoint_allows_updated_target_7d_and_enforces_identity():
    module = _module()
    checkpoint_with_attrs = SimpleNamespace(cell_id=8, rpt_cycle=200)
    checkpoint_with_maps = SimpleNamespace(
        metadata={"cell_id": 8, "rpt_cycle": 200},
        provenance={"cell_id": 8, "rpt_cycle": 200},
    )
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=(-18.0,) * 7,
        sei_reference_thickness_m=4.867060575855003e-09,
    )

    module.validate_checkpoint_for_adjacent_rpt(
        checkpoint_with_attrs, context, cell_id=8, start_rpt_cycle=200
    )
    module.validate_checkpoint_for_adjacent_rpt(
        checkpoint_with_maps, context, cell_id=8, start_rpt_cycle=200
    )

    conflicting_ckpt = SimpleNamespace(
        metadata={"cell_id": 8, "rpt_cycle": 200},
        provenance={"cell_id": 9, "rpt_cycle": 200},
    )
    with pytest.raises(ValueError, match="disagree|does not match"):
        module.validate_checkpoint_for_adjacent_rpt(
            conflicting_ckpt, context, cell_id=8, start_rpt_cycle=200
        )

    bad_ctx = SimpleNamespace(**vars(context))
    bad_ctx.rpt_cycle = 300
    with pytest.raises(ValueError, match="cell 8 / RPT200"):
        module.validate_checkpoint_for_adjacent_rpt(
            checkpoint_with_maps, bad_ctx, cell_id=8, start_rpt_cycle=200
        )

    anchor_ctx = SimpleNamespace(**vars(context))
    anchor_ctx.soc_zero_anchor_discharge_capacity_ah = 3.2
    with pytest.raises(ValueError, match="SOC zero anchor"):
        module.validate_checkpoint_for_adjacent_rpt(
            checkpoint_with_maps, anchor_ctx, cell_id=8, start_rpt_cycle=200
        )


def test_run_adjacent_rpt_mscc_orchestrates_end_to_end_and_refuses_overwrite(tmp_path):
    module = _module()
    out_dir = tmp_path / "run_out"
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"

    for rpt, val in ((200, 0.2), (300, 0.3)):
        p = data_dir / f"LG_MJ1/observations/cell_8/rpt_{rpt}/observation_qv.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, np.full((100, 2), val, dtype=np.float32))
    ckpt_path = (
        results_dir
        / "MSCC/endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text("{}", encoding="utf-8")

    upstream_7d = (-18.1, -4.3, -6.5, -9.9, -14.0, -9.6, -23.2)
    target_7d = (-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0)
    lsei_ref = 4.867060575855003e-09

    checkpoint = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        boundary=SimpleNamespace(accessible_fraction=0.98),
        pending_handoff=object(),
        mechanical_lam_increment_mol=1.0e-7,
    )
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=upstream_7d,
        sei_reference_thickness_m=lsei_ref,
    )

    captured = {}

    def fake_cont(**kwargs):
        captured["cont_kwargs"] = kwargs
        target = kwargs["assemble"](checkpoint, context)
        captured["assembled_target"] = target
        return {"status": "completed", "completed_cycles": 3}

    summary = module.run_adjacent_rpt_mscc(
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        action=(1.5, 1.0, 0.75, 0.5),
        cycles=3,
        output_dir=out_dir,
        data_dir=data_dir,
        results_dir=results_dir,
        run_terminal_0p1c=True,
        metadata_loader=lambda **kw: {
            "protocol_history": "DMMHD",
            "protocol_code": "M",
            "split": "development",
            "feature_source": "cached_query_features",
            "query_row": 29,
            "start_observation_capacity_ah": 3.22,
            "observed_end_capacity_ah": 3.12,
            "feature": np.zeros(433, dtype=np.float32),
        },
        seven_d_inferer=lambda **kw: {
            "seven_d_log10": list(target_7d),
            "seven_d_role": "interval_posterior_mean",
            "posterior_mean_role": "diagnostic_summary_only",
            "num_samples": 1000,
            "seed": 1106,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
        target_assembler=lambda **kw: SimpleNamespace(kind="target"),
        checkpoint_loader=lambda p: checkpoint,
        context_factory=lambda c: context,
        continuation_runner=fake_cont,
    )

    assert summary["status"] == "completed"
    inputs_doc = json.loads((out_dir / "inputs.json").read_text(encoding="utf-8"))
    assert inputs_doc["cell_id"] == 8
    assert inputs_doc["start_rpt_cycle"] == 200
    assert inputs_doc["end_rpt_cycle"] == 300
    assert inputs_doc["checkpoint_upstream_seven_d_log10"] == list(upstream_7d)
    assert inputs_doc["target_interval_seven_d_log10"] == list(target_7d)
    assert inputs_doc["parameter_truth_available"] is False
    assert inputs_doc["verdict_emitted"] is False
    assert len(inputs_doc["action_schedule"]["actions"]) == 3

    ck = captured["cont_kwargs"]
    assert ck["run_terminal_0p1c_diagnostic"] is True
    assert ck["rpt_tail_filename"] == "rpt200_tail.json"
    assert ck["terminal_0p1c_observation_qv"].shape == (100, 2)
    assert np.allclose(ck["terminal_0p1c_observation_qv"], 0.3)

    with pytest.raises(FileExistsError):
        module.run_adjacent_rpt_mscc(
            cell_id=8,
            start_rpt_cycle=200,
            end_rpt_cycle=300,
            action=(1.5, 1.0, 0.75, 0.5),
            cycles=3,
            output_dir=out_dir,
            data_dir=data_dir,
            results_dir=results_dir,
        )


def test_cli_dry_run_validates_inputs_without_running_solver(tmp_path, monkeypatch, capsys):
    cli = _cli_module()
    module = _module()

    called = {"cont": False}
    monkeypatch.setattr(
        module,
        "load_interval_metadata_and_feature",
        lambda **kw: {
            "protocol_history": "DMMHD",
            "protocol_code": "M",
            "split": "development",
            "feature_source": "cached_query_features",
            "query_row": 29,
            "start_observation_capacity_ah": 3.22,
            "observed_end_capacity_ah": 3.12,
            "feature": np.zeros(433, dtype=np.float32),
        },
    )
    monkeypatch.setattr(
        module,
        "infer_adjacent_rpt_seven_d",
        lambda **kw: {
            "seven_d_log10": [-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0],
            "seven_d_role": "interval_posterior_mean",
            "posterior_mean_role": "diagnostic_summary_only",
            "num_samples": 1000,
            "seed": 1106,
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
    )

    def _fail_if_called(**kw):
        called["cont"] = True
        raise AssertionError("dry-run must not invoke continuation runner")

    monkeypatch.setattr(module, "run_endpoint_continuation", _fail_if_called)

    ckpt = tmp_path / "ckpt.json"
    ckpt.write_text("{}", encoding="utf-8")
    code = cli.main(
        [
            "--cell-id",
            "8",
            "--start-rpt",
            "200",
            "--end-rpt",
            "300",
            "--action",
            "1.5",
            "1.0",
            "0.75",
            "0.5",
            "--cycles",
            "100",
            "--checkpoint",
            str(ckpt),
            "--run-terminal-0p1c",
            "--dry-run",
        ]
    )
    assert code == 0
    assert called["cont"] is False
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "dry_run_ready"
    assert out["cell_id"] == 8
    assert out["start_rpt_cycle"] == 200
    assert out["end_rpt_cycle"] == 300
    assert out["cycles"] == 100


def test_build_default_target_assembler_uses_start_rpt_11d_and_preserves_lsei_ref(
    monkeypatch,
):
    module = _module()
    import degradation.joule_mj1_wetted_domain_forward as wetted_mod

    forward_inits = []

    class _DummyForward:
        def __init__(self, *args, **kwargs):
            forward_inits.append(kwargs)

    monkeypatch.setattr(wetted_mod, "JouleMj1WettedDomainForward", _DummyForward)

    target_7d = [
        -18.01833702278137,
        -4.4027090091705325,
        -6.657411282539368,
        -9.8571558675766,
        -13.915469250679017,
        -9.742993221282958,
        -23.060670337677003,
    ]
    assemble, meta = module._build_default_target_assembler(
        root=ROOT,
        data_dir=ROOT / "data",
        results_dir=ROOT / "results",
        simulation_config_path=ROOT / "configs/joule_mj1_7d_simulation.json",
        prior_config_path=ROOT / "configs/sbi_0p1c_prior.json",
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        protocol_history="DMMHD",
        seven_d_info={
            "seven_d_log10": target_7d,
            "seven_d_mode": "posterior_mean",
            "seven_d_role": "interval_posterior_mean",
            "posterior_mean_role": "diagnostic_summary_only",
            "num_samples": 1000,
            "seed": 1106,
            "posterior_dir": str(ROOT / "results/7D/interval_posterior/formal_seed7_corrected"),
        },
    )

    from degradation.joule_mj1_endpoint_state import NativeEndpointContext

    lsei_ref = 4.867060575855003e-09
    boundary_stub = SimpleNamespace(accessible_fraction=0.99)
    handoff_stub = object()
    ckpt = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        boundary=boundary_stub,
        pending_handoff=handoff_stub,
        mechanical_lam_increment_mol=1.2e-7,
    )
    ctx = NativeEndpointContext(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member="DM/DM_8.csv",
        native_solution=object(),
        boundary=boundary_stub,
        mechanical_lam_increment_mol=1.2e-7,
        pending_handoff=handoff_stub,
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=65000.0,
        seven_d_log10_values=(-18.5,) * 7,
        sei_reference_thickness_m=lsei_ref,
        source_state_provenance={
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
        source_input_metadata={},
    )

    target = assemble(ckpt, ctx)
    assert meta["draw_start_11d"]["cell_id"] == 8
    assert meta["draw_start_11d"]["rpt_cycle"] == 200
    assert meta["solver"]["kind"] == "IDAKLUSolver"
    assert "mode" not in meta["solver"]
    assert meta["solver"]["configured_base_solver"]["kind"] == "CasadiSolver"
    assert len(forward_inits) == 1
    assert tuple(target.candidate.seven_d_log10_values) == pytest.approx(tuple(target_7d))
    assert target.candidate.parameter_values["Initial SEI thickness [m]"] == pytest.approx(lsei_ref)
    assert target.engine_kwargs["seven_d_source"]["start_rpt_cycle"] == 200
    assert target.engine_kwargs["seven_d_source"]["end_rpt_cycle"] == 300
    assert target.engine_kwargs["seven_d_source"]["parameter_truth_available"] is False

