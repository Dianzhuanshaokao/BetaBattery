from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from identification_11d.endpoint_condition import EndpointConditionUnsupported


def _dummy_11d_result(
    *,
    rpt_cycle: int,
    offset: float = 0.0,
    phase: str | None = None,
) -> dict:
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.sbi_0p1c_prior import sample_prior

    cfg = load_prior_config("configs/sbi_0p1c_prior.json")
    draws, _ = sample_prior(cfg, 1, seed=100 + rpt_cycle)
    coords = np.asarray(draws[0], dtype=float)
    coords[7] = float(np.clip(coords[7] + offset, -2.0, 2.0))
    return {
        "eleven_d_source": "conditional_sbi",
        "eleven_d_model_dir": "mock/multi_rpt_model",
        "eleven_d_mode": "draw",
        "sampling_coordinates_11d": coords.tolist(),
        "physical_values": {f"p_{i}": float(coords[i]) for i in range(11)},
        "source_phase": phase or f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
        "rpt_cycle": int(rpt_cycle),
        "draw_index": 0,
        "draw_count": 5,
        "seed": 1106,
        "rejection_report": {"status": "bounded_rejection_complete"},
        "condition_dimension": 188,
        "condition_block_dimensions": {"native_state": 176, "scalar": 12},
        "source_matched": False,
        "parameter_truth_available": False,
        "scientific_acceptance": False,
        "verdict_emitted": False,
    }


def _dummy_obs(*, scale: float = 1.0, full_rpt_complete: bool = True, source: str = "real_p2d_anchor") -> dict:
    qv = np.zeros((100, 2), dtype=np.float32)
    qv[:, 0] = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    qv[:, 1] = np.linspace(0.2, 0.95, 100, dtype=np.float32)
    return {
        "observation_source": source,
        "full_rpt_protocol_complete": bool(full_rpt_complete),
        "start_capacity_ah": 3.25 * scale,
        "end_observation_qv": qv,
        "observables": {
            "mean_charge_time_s": 3340.0 * scale,
            "mean_return_discharge_time_s": 2885.0 * scale,
            "cv_time_fraction": 0.18,
            "charge_time_drift_s": 0.12 * scale,
            "min_return_voltage_v": 3.30,
            "end_discharge_capacity_ah": 3.16 * scale,
            "end_charge_capacity_ah": 2.81 * scale,
            "early_cv_fraction": 0.0,
        },
        "observed_p2d_state": {
            "soh": 90.2 * scale,
            "resistance_ohm": 0.043,
            "lli_pct": 4.2,
        },
        "observed_p2d_std": {
            "soh": 0.25,
            "resistance_ohm": 0.001,
            "lli_pct": 0.15,
        },
    }


def _make_fake_checkpoints(tmp_path: Path, cycles: tuple[int, ...]) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for cyc in cycles:
        ckpt_dir = tmp_path / f"fake_ckpts/rpt_{cyc}/endpoint_full_charge"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_dir / "endpoint_checkpoint.json"
        ckpt_file.write_text(
            json.dumps(
                {
                    "cell_id": 8,
                    "rpt_cycle": cyc,
                    "source_phase": f"rpt{cyc}_full_charge_after_soc_pulses",
                }
            ),
            encoding="utf-8",
        )
        out[cyc] = ckpt_file
    return out


def _fake_context(cell_id: int, rpt_cycle: int) -> SimpleNamespace:
    return SimpleNamespace(
        cell_id=cell_id,
        rpt_cycle=rpt_cycle,
        source_phase=f"rpt{rpt_cycle}_full_charge_after_soc_pulses",
        sei_reference_thickness_m=5.0e-9,
        soc_zero_anchor_discharge_capacity_ah=3.20,
    )


def test_closed_loop_rolling_rpt200_to_400_causal_chain_and_dual_updates(tmp_path: Path) -> None:
    from identification_7d.mscc_closed_loop import run_mscc_closed_loop_rolling

    ckpts = _make_fake_checkpoints(tmp_path, (200,))
    call_log: dict[str, list] = {
        "eleven_d": [],
        "forward": [],
        "track_a_prep": [],
        "track_a_particle": [],
        "track_a_agg": [],
    }
    initial_qv = np.full((100, 2), 0.5, dtype=np.float32)

    def fake_context_loader(path: Path) -> SimpleNamespace:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return _fake_context(int(payload["cell_id"]), int(payload["rpt_cycle"]))

    def fake_11d_inferrer(*, context, observation_qv, model_dir, **kwargs) -> dict:
        call_log["eleven_d"].append((int(context.rpt_cycle), str(context.source_phase), float(np.mean(observation_qv))))
        return _dummy_11d_result(rpt_cycle=int(context.rpt_cycle), offset=0.02 * (int(context.rpt_cycle) - 200) / 100.0)

    def fake_forward_runner(*, cell_id, start_rpt_cycle, end_rpt_cycle, checkpoint_path, eleven_d_info, output_dir, seven_d_info=None, seven_d_inferer=None, **kwargs) -> dict:
        resolved_7d = seven_d_info if seven_d_info is not None else seven_d_inferer()
        call_log["forward"].append(
            {
                "interval": (int(start_rpt_cycle), int(end_rpt_cycle)),
                "checkpoint_path": str(checkpoint_path),
                "eleven_d_rpt": int(eleven_d_info["rpt_cycle"]),
                "seven_d_source_kind": str(resolved_7d["seven_d_source_kind"]),
                "seven_d_sei0": float(resolved_7d["seven_d_log10"][0]),
            }
        )
        out = Path(output_dir)
        ckpt_dir = out / "endpoint_full_charge"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "endpoint_checkpoint.json"
        ckpt_path.write_text(
            json.dumps(
                {
                    "cell_id": int(cell_id),
                    "rpt_cycle": int(end_rpt_cycle),
                    "source_phase": f"rpt{int(end_rpt_cycle)}_full_charge_after_soc_pulses",
                }
            ),
            encoding="utf-8",
        )
        return {
            "status": "completed",
            "cycle_records": [
                {"soh": 90.0 - 0.5 * (i + 1), "resistance_ohm": 0.043, "lli_pct": 4.0 + 0.1 * i}
                for i in range(3)
            ],
            "terminal_nominal_rpt": {
                "status": "completed",
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpt_path),
                "discharge_capacity_ah": 3.15,
            },
        }

    def fake_prep(*, output_dir, cell_id, start_rpt_cycle, end_rpt_cycle, checkpoint_path, resume_checkpoint_path, eleven_d_info, eleven_d_source, n_particles, **kwargs) -> dict:
        assert eleven_d_source == "conditional_sbi"
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        design_pts = np.zeros((int(n_particles), 7), dtype=float)
        design_pts[:, 0] = np.linspace(-18.6, -17.4, int(n_particles))
        design_pts[:, 1] = -4.28
        design = {
            "cell_id": int(cell_id),
            "start_rpt_cycle": int(start_rpt_cycle),
            "end_rpt_cycle": int(end_rpt_cycle),
            "eleven_d_rpt": int(eleven_d_info["rpt_cycle"]),
            "checkpoint_path": str(checkpoint_path),
            "n_particles": int(n_particles),
            "samples": [{"particle_index": i, "theta_log10": design_pts[i].tolist()} for i in range(int(n_particles))],
        }
        (out / "ensemble_design.json").write_text(json.dumps(design), encoding="utf-8")
        call_log["track_a_prep"].append((int(start_rpt_cycle), int(end_rpt_cycle), str(checkpoint_path), resume_checkpoint_path is not None))
        return {"status": "design_prepared", "output_dir": str(out)}

    def fake_particle(*, output_dir, particle_index, **kwargs) -> dict:
        out = Path(output_dir)
        pdir = out / "particles"
        pdir.mkdir(parents=True, exist_ok=True)
        design = json.loads((out / "ensemble_design.json").read_text(encoding="utf-8"))
        theta = np.asarray(design["samples"][int(particle_index)]["theta_log10"], dtype=float)
        shift = (theta[0] + 17.55)
        obs = _dummy_obs(scale=1.0 + 0.01 * shift)["observables"]
        rec = {
            "particle_index": int(particle_index),
            "theta_log10": theta.tolist(),
            "status": "completed",
            "y_obs": obs,
            "p2d_state": {"soh": 90.0, "resistance_ohm": 0.043, "lli_pct": 4.1},
        }
        (pdir / f"particle_{int(particle_index):03d}.json").write_text(json.dumps(rec), encoding="utf-8")
        call_log["track_a_particle"].append((int(design["start_rpt_cycle"]), int(particle_index)))
        return rec

    from identification_7d.mscc_track_a import TrackAClosedLoopCoordinator, TrackASeiParticleFilter
    from twin.posterior import TwinEstimator

    state_holder = {}

    def fake_agg(*, output_dir, target_observation, **kwargs) -> dict:
        out = Path(output_dir)
        design = json.loads((out / "ensemble_design.json").read_text(encoding="utf-8"))
        pdir = out / "particles"
        preds = [json.loads((pdir / f"particle_{i:03d}.json").read_text(encoding="utf-8")) for i in range(int(design["n_particles"]))]
        if "coord" not in state_holder:
            filt = TrackASeiParticleFilter(n_particles=int(design["n_particles"]), seed=2026)
            belief = filt.initialize()
            twin = TwinEstimator(
                feature_names=("soh", "resistance_ohm", "lli_pct"),
                process_noise={"soh": 0.1, "resistance_ohm": 0.001, "lli_pct": 0.1},
                rng_seed=7,
            )
            twin_belief = twin.initialize({"soh": 91.0, "resistance_ohm": 0.042, "lli_pct": 3.8})
            state_holder["coord"] = TrackAClosedLoopCoordinator(
                sei_filter=filt,
                sei_belief=belief,
                twin_estimator=twin,
                twin_belief=twin_belief,
            )
        coord = state_holder["coord"]
        report = coord.assimilate_rpt_interval(
            observed_observables=target_observation["observables"],
            particle_predictions=preds,
            observation_source=target_observation["observation_source"],
            observed_p2d_state=target_observation.get("observed_p2d_state"),
            observed_p2d_std=target_observation.get("observed_p2d_std"),
        )
        ckpt = out / "track_a_checkpoint.json"
        coord.save_checkpoint(ckpt)
        call_log["track_a_agg"].append((int(design["start_rpt_cycle"]), int(coord.sei_belief.interval_count)))
        return {
            "status": "updated",
            "interval_count": int(coord.sei_belief.interval_count),
            "posterior_mean_log10": report["sei_update"]["posterior_mean_log10"],
            "posterior_std_log10": report["sei_update"]["posterior_std_log10"],
            "posterior_prior_std_ratio": report["sei_update"]["posterior_prior_std_ratio"],
            "weak_dimensions_contracted": False,
            "noise_calibrated_from_hardware": False,
            "noise_scales_version": "uncalibrated_fisher_ruler_fallback",
            "track_a_checkpoint_path": str(ckpt),
            "twin_update": report.get("twin_update"),
        }

    run_dir = tmp_path / "closed_loop_run"
    summary = run_mscc_closed_loop_rolling(
        cell_id=8,
        rpt_cycles=(200, 300, 400),
        action=[1.0, 1.0, 1.0, 0.75],
        cycles_per_interval=3,
        initial_checkpoint_path=ckpts[200],
        eleven_d_model_dir=tmp_path / "mock_model",
        output_dir=run_dir,
        n_particles=8,
        seed=2026,
        observation_qv_source="explicit",
        start_observation_qv=initial_qv,
        target_interval_observations={
            (200, 300): _dummy_obs(scale=1.0, full_rpt_complete=True, source="real_p2d_anchor"),
            (300, 400): _dummy_obs(scale=0.98, full_rpt_complete=True, source="real_p2d_anchor"),
        },
        context_loader=fake_context_loader,
        eleven_d_inferrer=fake_11d_inferrer,
        interval_forward_runner=fake_forward_runner,
        track_a_preparer=fake_prep,
        track_a_particle_runner=fake_particle,
        track_a_aggregator=fake_agg,
    )

    assert summary["status"] == "completed"
    assert summary["rpt_cycles"] == [200, 300, 400]
    assert len(summary["intervals"]) == 2
    assert summary["initial_eleven_d"]["rpt_cycle"] == 200
    assert summary["initial_eleven_d"]["source_phase"] == "rpt200_full_charge_after_soc_pulses"
    assert summary["final_eleven_d"]["rpt_cycle"] == 400
    assert summary["final_eleven_d"]["source_phase"] == "rpt400_full_charge_after_soc_pulses"
    assert summary["initial_eleven_d"] != summary["final_eleven_d"]

    # 11D inference triggered initially at RPT200, then re-identified after each RPT gate at RPT300 and RPT400.
    assert [c[0] for c in call_log["eleven_d"]] == [200, 300, 400]

    # Interval 2 MUST warm-load from Interval 1's newly exported Twin RPT300 checkpoint & updated 11D/7D!
    fwd0, fwd1 = call_log["forward"]
    assert fwd0["interval"] == (200, 300)
    assert fwd0["eleven_d_rpt"] == 200
    assert fwd0["seven_d_source_kind"] == "track_a_registered_7d_prior"
    assert fwd1["interval"] == (300, 400)
    assert fwd1["eleven_d_rpt"] == 300
    assert fwd1["seven_d_source_kind"] == "track_a_checkpoint"
    assert Path(fwd1["checkpoint_path"]).resolve() == Path(summary["intervals"][0]["exported_twin_checkpoint_path"]).resolve()

    # Honest contract metadata preserved throughout.
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert summary["scientific_acceptance"] is False
    assert summary["noise_calibrated_from_hardware"] is False
    assert summary["noise_scales_version"] == "uncalibrated_fisher_ruler_fallback"
    assert summary["track_b_status"] == "frozen"
    assert summary["source_matched"] is False
    assert (run_dir / "closed_loop_summary.json").is_file()


def test_closed_loop_rpt_gate_blocks_incomplete_surrogate_and_unsupported_phase(tmp_path: Path) -> None:
    from identification_7d.mscc_closed_loop import (
        ClosedLoopRPTGateError,
        run_mscc_closed_loop_rolling,
    )

    ckpts = _make_fake_checkpoints(tmp_path, (200,))
    initial_qv = np.full((100, 2), 0.5, dtype=np.float32)

    def _ctx(p):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        return _fake_context(int(d["cell_id"]), int(d["rpt_cycle"]))

    def _fwd(*, cell_id, start_rpt_cycle, end_rpt_cycle, output_dir, **kwargs):
        out = Path(output_dir)
        ckpt_dir = out / "endpoint_full_charge"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / "endpoint_checkpoint.json"
        ckpt_path.write_text(
            json.dumps(
                {
                    "cell_id": int(cell_id),
                    "rpt_cycle": int(end_rpt_cycle),
                    "source_phase": f"rpt{int(end_rpt_cycle)}_full_charge_after_soc_pulses",
                }
            ),
            encoding="utf-8",
        )
        return {
            "status": "completed",
            "cycle_records": [{"soh": 90.0}],
            "terminal_nominal_rpt": {
                "status": "completed",
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpt_path),
            },
        }

    agg_called = []

    def _prep(*, output_dir, n_particles, **kwargs):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "ensemble_design.json").write_text(json.dumps({"samples": [{"particle_index": i} for i in range(n_particles)]}), encoding="utf-8")
        return {"status": "design_prepared"}

    def _part(*, output_dir, particle_index, **kwargs):
        return {"particle_index": particle_index, "status": "completed", "y_obs": {}}

    # Case A: incomplete RPT protocol -> must block updates and halt before interval 2.
    incomplete_dir = tmp_path / "blocked_incomplete"
    with pytest.raises(ClosedLoopRPTGateError, match="full_rpt_protocol_complete"):
        run_mscc_closed_loop_rolling(
            cell_id=8,
            rpt_cycles=(200, 300, 400),
            action=[1.0, 1.0, 1.0, 0.75],
            cycles_per_interval=3,
            initial_checkpoint_path=ckpts[200],
            eleven_d_model_dir=tmp_path / "mock_model",
            output_dir=incomplete_dir,
            n_particles=4,
            observation_qv_source="explicit",
            start_observation_qv=initial_qv,
            target_interval_observations={
                (200, 300): _dummy_obs(full_rpt_complete=False, source="real_p2d_anchor"),
                (300, 400): _dummy_obs(full_rpt_complete=True, source="real_p2d_anchor"),
            },
            context_loader=_ctx,
            eleven_d_inferrer=lambda *, context, **k: _dummy_11d_result(rpt_cycle=int(context.rpt_cycle)),
            interval_forward_runner=_fwd,
            track_a_preparer=_prep,
            track_a_particle_runner=_part,
            track_a_aggregator=lambda **k: agg_called.append(True) or {},
        )
    assert agg_called == []
    blocked_summary = json.loads((incomplete_dir / "closed_loop_summary.json").read_text(encoding="utf-8"))
    assert blocked_summary["status"] == "rpt_gate_blocked"

    # Case B: surrogate observation -> must block updates.
    surr_dir = tmp_path / "blocked_surrogate"
    with pytest.raises(ClosedLoopRPTGateError, match="observation_source"):
        run_mscc_closed_loop_rolling(
            cell_id=8,
            rpt_cycles=(200, 300),
            action=[1.0, 1.0, 1.0, 0.75],
            cycles_per_interval=3,
            initial_checkpoint_path=ckpts[200],
            eleven_d_model_dir=tmp_path / "mock_model",
            output_dir=surr_dir,
            n_particles=4,
            observation_qv_source="explicit",
            start_observation_qv=initial_qv,
            target_interval_observations={
                (200, 300): _dummy_obs(full_rpt_complete=True, source="surrogate"),
            },
            context_loader=_ctx,
            eleven_d_inferrer=lambda *, context, **k: _dummy_11d_result(rpt_cycle=int(context.rpt_cycle)),
            interval_forward_runner=_fwd,
            track_a_preparer=_prep,
            track_a_particle_runner=_part,
            track_a_aggregator=lambda **k: agg_called.append(True) or {},
        )
    assert agg_called == []

    # Case C: EndpointConditionUnsupported on RPT300 11D re-identification must propagate without fallback.
    def _reject_rpt300_11d(*, context, **kwargs):
        if int(context.rpt_cycle) >= 300:
            raise EndpointConditionUnsupported("v1 requires fixed source phase 'rpt200_full_charge_after_soc_pulses'")
        return _dummy_11d_result(rpt_cycle=int(context.rpt_cycle))

    with pytest.raises(EndpointConditionUnsupported):
        run_mscc_closed_loop_rolling(
            cell_id=8,
            rpt_cycles=(200, 300, 400),
            action=[1.0, 1.0, 1.0, 0.75],
            cycles_per_interval=3,
            initial_checkpoint_path=ckpts[200],
            eleven_d_model_dir=tmp_path / "single_rpt_model",
            output_dir=tmp_path / "blocked_unsupported",
            n_particles=4,
            observation_qv_source="explicit",
            start_observation_qv=initial_qv,
            target_interval_observations={
                (200, 300): _dummy_obs(full_rpt_complete=True, source="real_p2d_anchor"),
                (300, 400): _dummy_obs(full_rpt_complete=True, source="real_p2d_anchor"),
            },
            context_loader=_ctx,
            eleven_d_inferrer=_reject_rpt300_11d,
            interval_forward_runner=_fwd,
            track_a_preparer=_prep,
            track_a_particle_runner=_part,
            track_a_aggregator=lambda **k: {"status": "updated", "track_a_checkpoint_path": str(tmp_path / "c.json")},
        )


def test_closed_loop_hardware_mode_refuses_to_fabricate_mscc_telemetry(tmp_path: Path) -> None:
    from identification_7d.mscc_closed_loop import run_mscc_closed_loop_rolling

    ckpts = _make_fake_checkpoints(tmp_path, (200,))
    with pytest.raises(ValueError, match="real hardware MSCC observations"):
        run_mscc_closed_loop_rolling(
            cell_id=8,
            rpt_cycles=(200, 300, 400),
            action=[1.0, 1.0, 1.0, 0.75],
            initial_checkpoint_path=ckpts[200],
            eleven_d_model_dir=tmp_path / "mock_model",
            output_dir=tmp_path / "hw_missing",
            observation_qv_source="hardware_0p1c",
            target_interval_observations=None,
        )


def test_generate_p2d_anchor_trajectory_strips_oracle_leakage(tmp_path: Path) -> None:
    from identification_7d.mscc_closed_loop import generate_p2d_anchor_trajectory

    ckpts = _make_fake_checkpoints(tmp_path, (200,))
    qv = np.full((100, 2), 0.4, dtype=np.float32)

    def _anchor_runner(*, cell_id, start_rpt_cycle, end_rpt_cycle, checkpoint_path, output_dir, **kwargs):
        out = Path(output_dir)
        ckpt = out / "endpoint_full_charge/endpoint_checkpoint.json"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_text(json.dumps({"cell_id": cell_id, "rpt_cycle": end_rpt_cycle}), encoding="utf-8")
        # Include synthetic secret keys in raw runner output to verify sanitization removes them.
        return {
            "status": "completed",
            "secret_true_7d_theta": [-18.0] * 7,
            "cycle_records": [
                {
                    "completed": True,
                    "charge_time_s": 3300.0,
                    "mscc_charge_time_s": 3300.0,
                    "return_discharge_time_s": 2880.0,
                    "early_cv_triggered": False,
                    "observation": {"terminal_voltage_v": 3.31},
                    "trajectory": [
                        {"control": "CV", "phase": "cv", "duration_s": 500.0, "termination_kind": "CurrentTermination"}
                    ],
                }
            ],
            "terminal_nominal_rpt": {
                "status": "completed",
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpt),
                "discharge_capacity_ah": 3.15,
                "charge_capacity_ah": 2.81,
                "nominal_soh": 0.90,
                "qv_summary": {"model_encoded_qv": qv.tolist()},
            },
        }

    manifest = generate_p2d_anchor_trajectory(
        cell_id=8,
        rpt_cycles=(200, 300),
        action=[1.0, 1.0, 1.0, 0.75],
        cycles_per_interval=1,
        initial_checkpoint_path=ckpts[200],
        anchor_11d_info={"eleven_d_source": "explicit_test", "sampling_coordinates_11d": [0.0] * 11},
        anchor_7d_info={"seven_d_source": "explicit_test", "seven_d_log10": [-18.0, -4.28, -7.0, -10.0, -17.5, -8.5, -24.2]},
        output_dir=tmp_path / "anchor",
        interval_runner=_anchor_runner,
    )
    obs = manifest["interval_observations"][(200, 300)]
    assert obs["observation_source"] == "real_p2d_anchor"
    assert obs["full_rpt_protocol_complete"] is True
    assert "secret_true_7d_theta" not in json.dumps({k: v for k, v in obs.items() if k != "end_observation_qv"})
    assert np.asarray(obs["end_observation_qv"]).shape == (100, 2)


def test_closed_loop_cli_dry_run(tmp_path: Path, monkeypatch, capsys) -> None:
    import scripts.joule_mj1_mscc_closed_loop as cli

    ckpts = _make_fake_checkpoints(tmp_path, (200,))
    model_dir = tmp_path / "mock_model"
    model_dir.mkdir()
    out_dir = tmp_path / "cli_out"
    monkeypatch.setattr(
        "sys.argv",
        [
            "joule_mj1_mscc_closed_loop.py",
            "--cell-id",
            "8",
            "--rpt-cycles",
            "200",
            "300",
            "400",
            "--initial-checkpoint",
            str(ckpts[200]),
            "--eleven-d-model-dir",
            str(model_dir),
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
    )
    rc = cli.main()
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["rpt_cycles"] == [200, 300, 400]
    assert payload["parameter_truth_available"] is False
    assert not out_dir.exists()


def test_derive_native_identity_physical_11d_volume_weighted_continuation(monkeypatch) -> None:
    from types import SimpleNamespace
    from identification_7d.mscc_closed_loop import _derive_native_identity_physical_11d
    from data_processing.mj1_raw_qv import load_config
    from mscc_simulation.endpoint_initial_state import NativeParticleFields

    prior_cfg = load_config(Path("configs/sbi_0p1c_prior.json"))
    params_cfg = prior_cfg["prior"]["parameters"]
    base_coords = [0.5 * (p["low"] + p["high"]) for p in params_cfg]

    fake_fields = NativeParticleFields(
        negative_eps_s=np.array([0.62, 0.66], dtype=np.float64),
        positive_eps_s=np.array([0.54, 0.56], dtype=np.float64),
        negative_c_s_mol_m3=np.array([[28000.0, 29000.0], [30000.0, 31000.0]], dtype=np.float64),
        positive_c_s_mol_m3=np.array([[9000.0, 9500.0], [10000.0, 10500.0]], dtype=np.float64),
        negative_axial_weights=np.array([1.0, 3.0], dtype=np.float64),
        positive_axial_weights=np.array([2.0, 2.0], dtype=np.float64),
        negative_radial_weights=np.array([1.0, 7.0], dtype=np.float64),
        positive_radial_weights=np.array([1.0, 7.0], dtype=np.float64),
    )
    monkeypatch.setattr(
        "mscc_simulation.endpoint_initial_state.extract_native_particle_fields",
        lambda sol, target_model=None: fake_fields,
    )

    fake_ctx = SimpleNamespace(
        rpt_cycle=300,
        source_phase="rpt300_full_charge_after_soc_pulses",
        native_solution=SimpleNamespace(all_models=[object()]),
    )
    out = _derive_native_identity_physical_11d(
        fake_ctx,
        base_11d_info={"sampling_coordinates_11d": base_coords},
        prior_cfg=prior_cfg,
    )

    assert out["eleven_d_source"] == "native_plant_identity_continuation"
    assert out["rpt_cycle"] == 300
    assert len(out["sampling_coordinates_11d"]) == 11
    assert np.isclose(out["physical_values"]["eps_s_n"], 0.25 * 0.62 + 0.75 * 0.66)
    assert np.isclose(out["physical_values"]["eps_s_p"], 0.5 * 0.54 + 0.5 * 0.56)
    # Kinetic coordinates must remain identical to base_coords.
    assert np.allclose(out["sampling_coordinates_11d"][:7], base_coords[:7])
    assert out["sampling_coordinates_11d"][7] == pytest.approx(out["physical_values"]["eps_s_n"])
    assert out["sampling_coordinates_11d"][8] == pytest.approx(out["physical_values"]["eps_s_p"])
    assert out["parameter_truth_available"] is False


def test_anchor_and_track_a_real_schema_compatibility(tmp_path: Path) -> None:
    """Verify real-schema compatibility: CLI 7D preset metadata, pulse list, checkpoint_path, and nested observation."""
    import argparse
    import scripts.joule_mj1_mscc_closed_loop as cli
    from identification_7d.mscc_closed_loop import (
        _sanitized_p2d_state_from_rpt,
        generate_p2d_anchor_trajectory,
        run_mscc_closed_loop_rolling,
    )
    from identification_7d.mscc_track_a import TrackAClosedLoopCoordinator, TrackASeiParticleFilter
    from twin.posterior import TwinEstimator

    ns = argparse.Namespace(anchor_7d_log10=None, anchor_7d_preset="sei_shifted_benchmark")
    preset_7d = cli._build_anchor_7d_info(ns)
    assert preset_7d is not None
    for req_key in ("seven_d_source", "seven_d_role", "seven_d_mode", "num_samples", "seed", "seven_d_log10"):
        assert req_key in preset_7d

    # List-valued pulse_diagnostics emitted by run_nominal_rpt() must yield mean finite resistance_ohm.
    p2d_st = _sanitized_p2d_state_from_rpt(
        {
            "discharge_capacity_ah": 3.15,
            "pulse_diagnostics": [
                {"resistance_ohm": 0.008, "model_dcir_candidate_available": True},
                {"resistance_ohm": 0.012, "model_dcir_candidate_available": True},
                {"resistance_ohm": 9.999, "model_dcir_candidate_available": False},
            ],
        }
    )
    assert p2d_st["soh"] == pytest.approx(90.0)
    assert p2d_st["resistance_ohm"] == pytest.approx(0.010)

    ckpts = _make_fake_checkpoints(tmp_path, (200, 300, 400))
    qv1 = np.full((100, 2), 0.4, dtype=np.float32)
    qv2 = np.full((100, 2), 0.35, dtype=np.float32)
    seen_anchor_calls: list[dict] = []

    def _runner(*, start_rpt_cycle, end_rpt_cycle, start_observation_qv=None, seven_d_inferer=None, output_dir, **k):
        seven_d_payload = seven_d_inferer()
        seen_anchor_calls.append(
            {
                "interval": (start_rpt_cycle, end_rpt_cycle),
                "start_qv_is_none": start_observation_qv is None,
                "seven_d_mode": seven_d_payload.get("seven_d_mode"),
                "num_samples": seven_d_payload.get("num_samples"),
                "seed": seven_d_payload.get("seed"),
            }
        )
        return {
            "status": "completed",
            "anchor_discharge_capacity_ah": 3.168,
            "cycle_records": [{"charge_time_s": 3700.0, "mscc_charge_time_s": 3700.0, "return_discharge_time_s": 3000.0}],
            "terminal_nominal_rpt": {
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpts[int(end_rpt_cycle)]),
                "discharge_capacity_ah": 3.12 if int(end_rpt_cycle) == 300 else 3.05,
                "pulse_diagnostics": [{"resistance_ohm": 0.009, "model_dcir_candidate_available": True}],
                "qv_summary": {"model_encoded_qv": (qv1 if int(end_rpt_cycle) == 300 else qv2).tolist()},
            },
        }

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "identification_7d.mscc_closed_loop._default_native_context_loader",
            lambda p: _fake_context(8, int(json.loads(Path(p).read_text())["rpt_cycle"])),
        )
        mp.setattr(
            "identification_7d.mscc_closed_loop._derive_native_identity_physical_11d",
            lambda ctx, *, base_11d_info, prior_cfg: _dummy_11d_result(rpt_cycle=int(ctx.rpt_cycle)),
        )
        manifest = generate_p2d_anchor_trajectory(
            cell_id=8,
            rpt_cycles=(200, 300, 400),
            action=[1.0, 1.0, 1.0, 0.75],
            cycles_per_interval=1,
            initial_checkpoint_path=ckpts[200],
            anchor_11d_info={"eleven_d_source": "explicit", "sampling_coordinates_11d": [0.0] * 11},
            anchor_7d_info=preset_7d,
            output_dir=tmp_path / "anchor_multi",
            interval_runner=_runner,
        )
    assert len(seen_anchor_calls) == 2
    assert seen_anchor_calls[0]["start_qv_is_none"] is True
    assert seen_anchor_calls[1]["start_qv_is_none"] is False
    assert all(c["seven_d_mode"] == "explicit_vector" and c["num_samples"] == 1 and c["seed"] == 0 for c in seen_anchor_calls)
    obs1 = manifest["interval_observations"][(200, 300)]
    assert obs1["start_capacity_ah"] == pytest.approx(3.168)
    assert obs1["end_qv_mask"] is True
    assert "end_charge_capacity_ah" not in obs1["active_observables"]

    # Real aggregate_track_a_update emits "checkpoint_path" (not "track_a_checkpoint_path") and
    # real mscc_cycle_*.json records nest "temperature_k" under "observation".
    holder = {}
    agg_seen_payloads = []

    def _agg(*, output_dir, target_observation):
        agg_seen_payloads.append(dict(target_observation))
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if "coord" not in holder:
            f = TrackASeiParticleFilter(n_particles=4, seed=1)
            t = TwinEstimator(feature_names=("soh", "temperature_k"), process_noise={"soh": 0.1, "temperature_k": 0.1}, rng_seed=1)
            holder["coord"] = TrackAClosedLoopCoordinator(
                sei_filter=f,
                sei_belief=f.initialize(),
                twin_estimator=t,
                twin_belief=t.initialize({"soh": 90.0, "temperature_k": 298.15}),
            )
        ckpt_file = out / "track_a_checkpoint.json"
        holder["coord"].save_checkpoint(ckpt_file)
        return {"status": "updated", "checkpoint_path": str(ckpt_file)}

    seen_prep_resumes = []

    def _prep_strict(**k):
        out_p = Path(k["output_dir"])
        # Match prepare_track_a_ensemble strict non-overwrite guard.
        if out_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing Track A output directory: {out_p}")
        out_p.mkdir(parents=True, exist_ok=False)
        if k.get("resume_checkpoint_path") is not None:
            resumed = TrackAClosedLoopCoordinator.load_checkpoint(k["resume_checkpoint_path"])
            seen_prep_resumes.append(int(resumed.twin_belief.step_count))
        return {"status": "design_prepared"}

    summary = run_mscc_closed_loop_rolling(
        cell_id=8,
        rpt_cycles=(200, 300, 400),
        action=[1.0, 1.0, 1.0, 0.75],
        cycles_per_interval=1,
        initial_checkpoint_path=ckpts[200],
        eleven_d_model_dir=tmp_path / "m",
        output_dir=tmp_path / "cl_real_schema",
        n_particles=4,
        observation_qv_source="explicit",
        start_observation_qv=qv1,
        target_interval_observations={
            (200, 300): {**_dummy_obs(), "end_qv_mask": True, "active_observables": list(obs1["active_observables"])},
            (300, 400): {**_dummy_obs(), "end_qv_mask": True, "active_observables": list(obs1["active_observables"])},
        },
        context_loader=lambda p: _fake_context(8, int(json.loads(Path(p).read_text())["rpt_cycle"])),
        eleven_d_inferrer=lambda *, context, **k: _dummy_11d_result(rpt_cycle=int(context.rpt_cycle)),
        interval_forward_runner=lambda *, cell_id, end_rpt_cycle, output_dir, **k: {
            "status": "completed",
            "cycle_records": [{"observation": {"temperature_k": 298.15}}],
            "terminal_nominal_rpt": {
                "full_rpt_protocol_complete": True,
                "checkpoint_exported": True,
                "checkpoint_path": str(ckpts[int(end_rpt_cycle)]),
                "discharge_capacity_ah": 3.1,
            },
        },
        track_a_preparer=_prep_strict,
        track_a_particle_runner=lambda **k: {"status": "completed"},
        track_a_aggregator=_agg,
    )
    assert summary["status"] == "completed"
    assert len(agg_seen_payloads) == 2
    assert agg_seen_payloads[0]["end_qv_mask"] is True
    assert agg_seen_payloads[0]["active_observables"] == list(obs1["active_observables"])
    assert seen_prep_resumes == [1]
