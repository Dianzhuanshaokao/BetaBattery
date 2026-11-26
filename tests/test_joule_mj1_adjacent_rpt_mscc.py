"""Unit and workflow tests for arbitrary-RPT Mode A / Mode B / M-D-H MSCC continuation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from data_processing.mj1_raw_qv import load_external_rpt_qv
from identification_11d.endpoint_condition import EndpointConditionUnsupported
from mscc_simulation.mscc_protocol import mdh_to_mscc_action, resolve_mscc_action
from mscc_simulation.equation_diagnostic import EquationDiagnosticSpec

ROOT = Path(__file__).resolve().parents[1]


def _module():
    import mscc_simulation.arbitrary_rpt_runner as module

    return module


def _cli_module():
    path = ROOT / "scripts/joule_mj1_adjacent_rpt_mscc.py"
    spec = importlib.util.spec_from_file_location("joule_mj1_adjacent_rpt_mscc_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_validate_adjacent_rpt_pair_supports_arbitrary_milestones_and_rejects_invalid():
    module = _module()

    assert module.validate_adjacent_rpt_pair(8, 0, 100) == (8, 0, 100)
    assert module.validate_adjacent_rpt_pair(8, 100, 200) == (8, 100, 200)
    assert module.validate_adjacent_rpt_pair(8, 150, 250) == (8, 150, 250)
    assert module.validate_adjacent_rpt_pair(8, 200, 300) == (8, 200, 300)
    assert module.validate_adjacent_rpt_pair(77, 400, 500) == (77, 400, 500)

    with pytest.raises(ValueError, match="start_rpt_cycle"):
        module.validate_adjacent_rpt_pair(8, -1, 100)
    with pytest.raises(ValueError, match="exceed"):
        module.validate_adjacent_rpt_pair(8, 200, 200)
    with pytest.raises(ValueError, match="cell_id"):
        module.validate_adjacent_rpt_pair(0, 200, 300)
    with pytest.raises(ValueError, match="cell_id"):
        module.validate_adjacent_rpt_pair(True, 200, 300)


def test_expand_action_schedule_and_mdh_rewriting():
    module = _module()

    repeated = module.expand_action_schedule(action=(1.5, 1.0, 0.75, 0.5), cycles=100)
    assert len(repeated) == 100
    assert repeated[0] == (1.5, 1.0, 0.75, 0.5)
    assert repeated[-1] == (1.5, 1.0, 0.75, 0.5)

    explicit = module.expand_action_schedule(
        action_schedule=((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0)),
    )
    assert explicit == ((1.5, 1.0, 0.75, 0.5), (1.0, 1.0, 1.0, 1.0))

    d_action, d_meta = mdh_to_mscc_action("D")
    assert d_action == (2.0, 2.0, 0.5, 0.5)
    assert d_meta["source_protocol"] == "D"
    assert d_meta["exact_waveform_match"] is False
    h_action, _ = resolve_mscc_action(mdh_protocol="h")
    assert h_action == (2.0, 2.0, 1.5, 0.5)
    m_action, _ = resolve_mscc_action(mdh_protocol="M")
    assert m_action == (0.5, 0.5, 0.5, 0.5)

    with pytest.raises(ValueError):
        module.expand_action_schedule(action=(2.5, 1.0, 0.75, 0.5), cycles=10)
    with pytest.raises(ValueError):
        module.expand_action_schedule(
            action=(1.5, 1.0, 0.75, 0.5),
            action_schedule=((1.0, 1.0, 1.0, 1.0),),
        )
    with pytest.raises(ValueError):
        resolve_mscc_action(action=(1.0, 1.0, 1.0, 1.0), mdh_protocol="D")


def test_load_external_rpt_qv_supports_csv_npy_npz_json(tmp_path):
    q_ah = np.linspace(0.0, 3.35, 50)
    v_v = np.linspace(4.19, 2.50, 50)

    csv_path = tmp_path / "rpt_mah.csv"
    csv_path.write_text(
        "capacity_ah,voltage_v\n"
        + "\n".join(f"{q * 1000.0:.6f},{v:.6f}" for q, v in zip(q_ah, v_v)),
        encoding="utf-8",
    )
    enc_csv, meta_csv = load_external_rpt_qv(csv_path, capacity_unit="auto")
    assert enc_csv.shape == (100, 2) and enc_csv.dtype == np.float32
    assert meta_csv["capacity_unit_applied"] == "mAh_to_Ah"
    assert enc_csv[-1, 0] == pytest.approx(3.35 / 3.5, rel=1e-4)

    npz_path = tmp_path / "rpt.npz"
    np.savez(npz_path, capacity_ah=q_ah, voltage_v=v_v)
    enc_npz, meta_npz = load_external_rpt_qv(npz_path, capacity_unit="ah")
    assert np.allclose(enc_csv, enc_npz, atol=1e-5)
    assert meta_npz["capacity_unit_applied"] == "Ah"

    json_path = tmp_path / "rpt.json"
    json_path.write_text(json.dumps({"encoded_qv": enc_csv.tolist()}), encoding="utf-8")
    enc_json, meta_json = load_external_rpt_qv(json_path)
    assert np.allclose(enc_json, enc_csv)
    assert meta_json["input_format"] == "encoded_100x2"


def test_resolve_endpoint_checkpoint_path_supports_shared_and_arbitrary_and_errors(tmp_path):
    module = _module()
    results_dir = tmp_path / "results"

    cell8_ckpt = (
        results_dir
        / "MSCC/endpoint_shared_native/cell_8/interval/endpoint_full_charge/endpoint_checkpoint.json"
    )
    cell8_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cell8_ckpt.write_text("{}", encoding="utf-8")

    cell15_ckpt = results_dir / "MSCC/cell_15/rpt_150/endpoint_checkpoint.json"
    cell15_ckpt.parent.mkdir(parents=True, exist_ok=True)
    cell15_ckpt.write_text("{}", encoding="utf-8")

    assert (
        module.resolve_endpoint_checkpoint_path(results_dir=results_dir, cell_id=8, start_rpt_cycle=200)
        == cell8_ckpt.resolve()
    )
    assert (
        module.resolve_endpoint_checkpoint_path(results_dir=results_dir, cell_id=15, start_rpt_cycle=150)
        == cell15_ckpt.resolve()
    )
    assert (
        module.resolve_endpoint_checkpoint_path(
            results_dir=results_dir, cell_id=9, start_rpt_cycle=200, allow_missing=True
        )
        is None
    )
    with pytest.raises(FileNotFoundError, match="cell 9"):
        module.resolve_endpoint_checkpoint_path(results_dir=results_dir, cell_id=9, start_rpt_cycle=200)


def test_validate_checkpoint_for_adjacent_rpt_checks_identity():
    module = _module()
    good = SimpleNamespace(cell_id=8, rpt_cycle=150)
    module.validate_checkpoint_for_adjacent_rpt(good, cell_id=8, start_rpt_cycle=150)

    with pytest.raises(ValueError, match="cell_id"):
        module.validate_checkpoint_for_adjacent_rpt(SimpleNamespace(cell_id=9, rpt_cycle=150), cell_id=8, start_rpt_cycle=150)
    with pytest.raises(ValueError, match="start_rpt_cycle"):
        module.validate_checkpoint_for_adjacent_rpt(SimpleNamespace(cell_id=8, rpt_cycle=200), cell_id=8, start_rpt_cycle=150)


def test_run_mscc_mode_a_arbitrary_rpt_and_terminal_rpt_export(tmp_path):
    module = _module()
    out_dir = tmp_path / "run_mode_a"
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"

    for rpt, val in ((150, 0.2), (250, 0.3)):
        p = data_dir / f"LG_MJ1/observations/cell_8/rpt_{rpt}/observation_qv.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, np.full((100, 2), val, dtype=np.float32))
    f8_csv = data_dir / "LG_MJ1/raw/relaxation data/F/RAW CSV/F_8.csv"
    f8_csv.parent.mkdir(parents=True, exist_ok=True)
    v_mode0 = np.linspace(3.55, 4.08, 17)
    v_mode1 = np.linspace(3.60, 4.12, 17)
    f8_row = ["0.0"] + [f"{v:.4f}" for v in v_mode0] + [f"{v:.4f}" for v in v_mode1]
    f8_csv.write_text(",".join(f8_row) + "\n", encoding="utf-8")
    ckpt_path = results_dir / "MSCC/cell_8/rpt_150/endpoint_checkpoint.json"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text("{}", encoding="utf-8")

    checkpoint = SimpleNamespace(
        cell_id=8,
        rpt_cycle=150,
        boundary=SimpleNamespace(accessible_fraction=0.98),
        pending_handoff=object(),
        mechanical_lam_increment_mol=1.0e-7,
    )
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=150,
        source_phase="rpt150_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=(-18.1, -4.3, -6.5, -9.9, -14.0, -9.6, -23.2),
        sei_reference_thickness_m=4.867060575855003e-09,
    )
    captured = {}

    def fake_cont(ckpt, ctx, *, target, **kwargs):
        captured["target"] = target
        captured["cont_kwargs"] = kwargs
        return {"status": "completed", "completed_cycles": 100}

    summary = module.run_mscc_from_rpt(
        cell_id=8,
        start_rpt_cycle=150,
        cycles=100,
        action=(1.5, 1.0, 0.75, 0.5),
        output_dir=out_dir,
        data_dir=data_dir,
        results_dir=results_dir,
        seven_d_inferer=lambda: {"seven_d_log10": [-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0], "seven_d_role": "track_a"},
        target_assembler=lambda c, k: SimpleNamespace(kind="mode_a_target"),
        checkpoint_loader=lambda p: checkpoint,
        context_factory=lambda c: context,
        continuation_runner=fake_cont,
    )
    assert summary["status"] == "completed"
    assert "equation_diagnostic" not in summary
    assert summary["initialization_mode"] == "native_checkpoint"
    assert summary["start_rpt_cycle"] == 150
    assert summary["end_rpt_cycle"] == 250
    assert captured["cont_kwargs"]["run_terminal_nominal_rpt"] is True
    assert captured["cont_kwargs"]["terminal_rpt_cycle"] == 250
    assert "equation_diagnostic" not in captured["cont_kwargs"]
    assert Path(captured["cont_kwargs"]["terminal_checkpoint_dir"]) == (out_dir / "rpt_250_checkpoint").resolve()

    with pytest.raises(FileExistsError):
        module.run_mscc_from_rpt(
            cell_id=8, start_rpt_cycle=150, cycles=100, action=(1.5, 1.0, 0.75, 0.5),
            output_dir=out_dir, data_dir=data_dir, results_dir=results_dir,
        )


def test_run_mscc_mode_b_cold_external_qv_and_mdh_rewrite(tmp_path):
    module = _module()
    q_ah = np.linspace(0.0, 3.4, 30)
    v_v = np.linspace(4.18, 2.51, 30)
    qv_csv = tmp_path / "external_bol.csv"
    qv_csv.write_text(
        "capacity_ah,voltage_v\n" + "\n".join(f"{q:.6f},{v:.6f}" for q, v in zip(q_ah, v_v)),
        encoding="utf-8",
    )

    from data_processing.mj1_raw_qv import build_custom_rpt_reference_proxy, load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior

    fake_coords = sample_prior(load_prior_config(ROOT / "configs/sbi_0p1c_prior.json"), 1, seed=3)[0][0].tolist()
    called = {"snapshot": False}

    def fake_snapshot_11d(**kwargs):
        called["snapshot"] = True
        assert kwargs["observation_qv"].shape == (100, 2)
        return {
            "eleven_d_source": "snapshot_0p1c",
            "eleven_d_mode": "draw",
            "summary_role": "snapshot_posterior_draw",
            "sampling_coordinates_11d": fake_coords,
        }

    # Missing F_99.csv without explicit rpt_reference must refuse rather than substituting F_1.csv
    with pytest.raises(FileNotFoundError):
        module.run_mscc_from_rpt(
            cell_id=99,
            start_rpt_cycle=0,
            cycles=100,
            mdh_protocol="D",
            external_qv_input=qv_csv,
            eleven_d_inferer=fake_snapshot_11d,
            seven_d_source="prior_mode",
            dry_run=True,
            data_dir=tmp_path / "data",
            results_dir=tmp_path / "results",
        )

    explicit_ref = build_custom_rpt_reference_proxy(
        cell_id=99,
        protocol_code="D",
        reference_voltage_v=np.vstack([np.linspace(3.55, 4.08, 17), np.linspace(3.60, 4.12, 17)]),
    )
    dry = module.run_mscc_from_rpt(
        cell_id=99,
        start_rpt_cycle=0,
        cycles=100,
        mdh_protocol="D",
        external_qv_input=qv_csv,
        rpt_reference=explicit_ref,
        eleven_d_inferer=fake_snapshot_11d,
        seven_d_source="prior_mode",
        dry_run=True,
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
    )
    assert called["snapshot"] is True
    assert dry["status"] == "dry_run_ready"
    assert dry["initialization_mode"] == "cold_qv"
    assert dry["eleven_d_source"] == "snapshot_0p1c"
    assert dry["mscc_protocol_adaptation"]["source_protocol"] == "D"
    assert dry["action_first"] == [2.0, 2.0, 0.5, 0.5]
    assert dry["action_schedule_length"] == 100
    assert dry["terminal_rpt_cycle"] == 100


def test_build_default_target_assembler_conditional_11d_and_strict_rejection(monkeypatch, tmp_path):
    module = _module()
    import mscc_simulation.wetted_domain_forward as wetted_mod
    from data_processing.mj1_raw_qv import (
        build_custom_rpt_reference_proxy,
        load_config as load_prior_config,
    )
    from identification_11d.sbi_0p1c_prior import sample_prior
    from mscc_simulation.endpoint_state import NativeEndpointContext

    monkeypatch.setattr(wetted_mod, "JouleMj1WettedDomainForward", lambda *a, **kw: SimpleNamespace(kind="dummy_fwd"))

    fake_coords = sample_prior(load_prior_config(ROOT / "configs/sbi_0p1c_prior.json"), 1, seed=7)[0][0].tolist()
    called = {"11d": False}

    def fake_11d_inferer(**kwargs):
        called["11d"] = True
        assert kwargs["allow_any_full_charge_cycle"] is True
        return {
            "eleven_d_source": "conditional_sbi",
            "eleven_d_mode": "draw",
            "summary_role": "bounded_posterior_draw",
            "model_dir": str((tmp_path / "m11d").resolve()),
            "sampling_coordinates_11d": list(fake_coords),
            "parameter_truth_available": False,
            "verdict_emitted": False,
        }

    ctx = NativeEndpointContext(
        cell_id=8,
        rpt_cycle=150,
        source_phase="rpt150_full_charge_after_soc_pulses",
        source_status="pybamm_solution",
        source_member="MSCC",
        native_solution=object(),
        boundary=SimpleNamespace(accessible_fraction=0.98),
        mechanical_lam_increment_mol=1.0e-7,
        pending_handoff=object(),
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=95000.0,
        seven_d_log10_values=(-17.0, -4.522879, -5.60206, -8.60206, -8.0, -8.0, -20.0),
        sei_reference_thickness_m=4.867060575855003e-09,
        source_state_provenance={"material_volume_porosity_candidate": True, "positive_current_candidate": True},
        source_input_metadata={},
    )
    ckpt = SimpleNamespace(
        cell_id=8, rpt_cycle=150, boundary=ctx.boundary, pending_handoff=ctx.pending_handoff,
        mechanical_lam_increment_mol=ctx.mechanical_lam_increment_mol,
    )
    qv = np.stack(
        [np.linspace(0.0, 0.9, 100), np.linspace(1.0, 0.0, 100)], axis=1
    ).astype(np.float32)
    reference = build_custom_rpt_reference_proxy(
        cell_id=8,
        protocol_code="MSCC",
        reference_voltage_v=np.vstack([
            np.linspace(3.55, 4.08, 17),
            np.linspace(3.60, 4.12, 17),
        ]),
    )

    assemble, meta = module._build_default_target_assembler(
        root=ROOT,
        data_dir=ROOT / "data",
        results_dir=ROOT / "results",
        simulation_config_path=ROOT / "configs/mscc_simulation.json",
        prior_config_path=ROOT / "configs/sbi_0p1c_prior.json",
        cell_id=8,
        start_rpt_cycle=150,
        end_rpt_cycle=250,
        protocol_history="MSCC",
        seven_d_info={
            "seven_d_log10": [-18.0, -4.4, -6.6, -9.8, -13.9, -9.7, -23.0],
            "seven_d_mode": "posterior_mean",
            "seven_d_role": "track_a_sei2d_posterior_mean",
            "num_samples": 32,
            "seed": 1106,
        },
        eleven_d_source="conditional_sbi",
        eleven_d_model_dir=tmp_path / "m11d",
        eleven_d_inferer=fake_11d_inferer,
        start_observation_qv=qv,
        context=ctx,
        rpt_reference=reference,
    )
    target = assemble(ckpt, ctx)
    assert called["11d"] is True
    assert list(target.request.sampling_coordinates_11d) == pytest.approx(fake_coords)

    with pytest.raises(EndpointConditionUnsupported):
        module._build_default_target_assembler(
            root=ROOT,
            data_dir=ROOT / "data",
            results_dir=ROOT / "results",
            simulation_config_path=ROOT / "configs/mscc_simulation.json",
            prior_config_path=ROOT / "configs/sbi_0p1c_prior.json",
            cell_id=8,
            start_rpt_cycle=150,
            end_rpt_cycle=250,
            protocol_history="MSCC",
            seven_d_info={"seven_d_log10": [-18.0] * 7, "seven_d_mode": "posterior_mean", "seven_d_role": "track_a_sei2d_posterior_mean"},
            eleven_d_source="conditional_sbi",
            eleven_d_model_dir=tmp_path / "m11d",
            eleven_d_inferer=lambda **kw: (_ for _ in ()).throw(EndpointConditionUnsupported("bad phase")),
            start_observation_qv=qv,
            context=ctx,
            rpt_reference=reference,
        )


def test_cli_dry_run_supports_mdh_and_external_qv(tmp_path, monkeypatch, capsys):
    cli = _cli_module()
    q_ah = np.linspace(0.0, 3.2, 20)
    v_v = np.linspace(4.15, 2.52, 20)
    qv_csv = tmp_path / "ext_qv.csv"
    qv_csv.write_text(
        "capacity_ah,voltage_v\n" + "\n".join(f"{q:.6f},{v:.6f}" for q, v in zip(q_ah, v_v)),
        encoding="utf-8",
    )

    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior
    import mscc_simulation.arbitrary_rpt_runner as runner

    fake_coords = sample_prior(load_prior_config(ROOT / "configs/sbi_0p1c_prior.json"), 1, seed=5)[0][0].tolist()
    orig = runner.run_mscc_from_rpt

    def _patched(**kw):
        kw["eleven_d_info"] = {"sampling_coordinates_11d": fake_coords, "eleven_d_source": "snapshot_0p1c"}
        return orig(**kw)

    monkeypatch.setattr(runner, "run_mscc_from_rpt", _patched)
    rc = cli.main(
        [
            "--cell-id", "42",
            "--start-rpt", "0",
            "--cycles", "100",
            "--mdh-protocol", "H",
            "--external-qv", str(qv_csv),
            "--seven-d-source", "prior_mode",
            "--dry-run",
        ]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run_ready"
    assert payload["initialization_mode"] == "cold_qv"
    assert payload["action_first"] == [2.0, 2.0, 1.5, 0.5]
    assert payload["start_rpt_cycle"] == 0
    assert payload["end_rpt_cycle"] == 100


def test_run_mscc_mode_b_non_dry_run_wires_candidate_and_bol_chain(tmp_path, monkeypatch):
    module = _module()
    from data_processing.mj1_raw_qv import build_custom_rpt_reference_proxy, load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior
    import mscc_simulation.rpt_protocol as rpt_proto
    from mscc_simulation.wetted_domain import SolidLithiumInventory
    from mscc_simulation.wetted_domain_forward import WettedDomainHandoff

    fake_coords = sample_prior(load_prior_config(ROOT / "configs/sbi_0p1c_prior.json"), 1, seed=9)[0][0].tolist()
    qv = np.stack([np.linspace(0.0, 0.9, 100), np.linspace(1.0, 0.0, 100)], axis=1).astype(np.float32)
    explicit_ref = build_custom_rpt_reference_proxy(
        cell_id=77,
        protocol_code="D",
        reference_voltage_v=np.vstack([np.linspace(3.55, 4.08, 17), np.linspace(3.60, 4.12, 17)]),
    )
    monkeypatch.setattr(
        rpt_proto,
        "_initial_handoff",
        lambda **kw: WettedDomainHandoff(1.0, 1.0, 1.0e-3, 1.0e-3, 4.0e-6, SolidLithiumInventory(0, 0, 0, 0, 0, 0)),
    )

    seen: dict[str, Any] = {}

    def fake_cont(ckpt, ctx, *, target, chain_runner=None, **kwargs):
        assert ckpt is None
        assert isinstance(target.request.physical_parameters_by_name, dict)
        assert len(target.request.physical_parameters_by_name) == 11
        seen["params"] = dict(target.request.physical_parameters_by_name)
        seen["has_chain_runner"] = callable(chain_runner)
        seen["candidate"] = target.candidate
        return {"status": "completed", "completed_cycles": 5}

    out_dir = tmp_path / "mode_b_run"
    summary = module.run_mscc_from_rpt(
        cell_id=77,
        start_rpt_cycle=0,
        cycles=5,
        mdh_protocol="D",
        initialization_mode="cold_qv",
        start_observation_qv=qv,
        rpt_reference=explicit_ref,
        eleven_d_info={
            "eleven_d_source": "snapshot_0p1c",
            "eleven_d_mode": "draw",
            "sampling_coordinates_11d": fake_coords,
        },
        seven_d_source="prior_mode",
        output_dir=out_dir,
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
        continuation_runner=fake_cont,
    )
    assert summary["status"] == "completed"
    assert summary["initialization_mode"] == "cold_qv"
    assert seen["has_chain_runner"] is True
    assert len(seen["params"]) == 11
    assert (out_dir / "adjacent_rpt_mscc_summary.json").is_file()


def test_run_mscc_from_rpt_allows_preflight_cycles_shorter_than_rpt_span(tmp_path):
    module = _module()
    from data_processing.mj1_raw_qv import build_custom_rpt_reference_proxy, load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior

    assert module.validate_rpt_interval(20, 100, end_rpt_cycle=200) == (20, 100, 200, 100)
    assert module.validate_rpt_interval(20, 100, end_rpt_cycle=200, cycles=2) == (20, 100, 200, 2)

    fake_coords = sample_prior(load_prior_config(ROOT / "configs/sbi_0p1c_prior.json"), 1, seed=11)[0][0].tolist()
    qv = np.stack([np.linspace(0.0, 0.9, 100), np.linspace(1.0, 0.0, 100)], axis=1).astype(np.float32)
    explicit_ref = build_custom_rpt_reference_proxy(
        cell_id=20,
        protocol_code="H",
        reference_voltage_v=np.vstack([np.linspace(3.55, 4.08, 17), np.linspace(3.60, 4.12, 17)]),
    )
    dry = module.run_mscc_from_rpt(
        cell_id=20,
        start_rpt_cycle=100,
        end_rpt_cycle=200,
        action_schedule=[[0.5, 0.5, 0.5, 0.5]],
        initialization_mode="cold_qv",
        start_observation_qv=qv,
        rpt_reference=explicit_ref,
        eleven_d_info={"eleven_d_source": "snapshot_0p1c", "eleven_d_mode": "draw", "sampling_coordinates_11d": fake_coords},
        seven_d_source="prior_mode",
        dry_run=True,
        data_dir=tmp_path / "data",
        results_dir=tmp_path / "results",
    )
    assert dry["status"] == "dry_run_ready"
    assert dry["start_rpt_cycle"] == 100
    assert dry["end_rpt_cycle"] == 200
    assert dry["cycles"] == 1
    assert dry["action_schedule_length"] == 1
    assert dry["terminal_rpt_cycle"] == 200

    with pytest.raises(ValueError, match="action_schedule length"):
        module.run_mscc_from_rpt(
            cell_id=20,
            start_rpt_cycle=100,
            end_rpt_cycle=200,
            cycles=5,
            action_schedule=[[0.5, 0.5, 0.5, 0.5]],
            initialization_mode="cold_qv",
            start_observation_qv=qv,
            rpt_reference=explicit_ref,
            eleven_d_info={"eleven_d_source": "snapshot_0p1c", "eleven_d_mode": "draw", "sampling_coordinates_11d": fake_coords},
            seven_d_source="prior_mode",
            dry_run=True,
            data_dir=tmp_path / "data",
            results_dir=tmp_path / "results",
        )


@pytest.mark.parametrize("split", ["validation", "test"])
def test_equation_diagnostic_rejects_non_development_split(tmp_path, split):
    module = _module()
    from data_processing.mj1_raw_qv import build_custom_rpt_reference_proxy

    reference = build_custom_rpt_reference_proxy(
        cell_id=31,
        protocol_code="D",
        reference_voltage_v=np.vstack([
            np.linspace(3.55, 4.08, 17),
            np.linspace(3.60, 4.12, 17),
        ]),
    )
    diagnostic = EquationDiagnosticSpec(
        track="e1_intermediate_lam",
        candidate_id=f"split-gate-{split}",
        allow_outside_registered_7d_prior=True,
    )
    with pytest.raises(ValueError, match="development split"):
        module.run_mscc_from_rpt(
            cell_id=31,
            start_rpt_cycle=200,
            cycles=1,
            action=(0.5, 0.5, 0.5, 0.5),
            initialization_mode="cold_qv",
            start_observation_qv=np.column_stack((np.linspace(0, 0.02, 100), np.linspace(1, 0, 100))),
            rpt_reference=reference,
            eleven_d_source="snapshot_0p1c",
            eleven_d_info={
                "eleven_d_source": "snapshot_0p1c",
                "eleven_d_mode": "draw",
                "sampling_coordinates_11d": [0.0] * 11,
            },
            seven_d_source="prior_mode",
            output_dir=tmp_path / f"split_{split}",
            data_dir=tmp_path / "data",
            results_dir=tmp_path / "results",
            metadata_loader=lambda **kwargs: {
                "split": split,
                "protocol_history": "D",
                "protocol_code": "D",
                "source_protocol": "D",
            },
            equation_diagnostic=diagnostic,
        )
