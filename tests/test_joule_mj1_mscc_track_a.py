from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from identification_7d.mscc_precheck import OBSERVABLE_NAMES
from identification_7d.mscc_track_a import (
    DEFAULT_TRACK_A_SEI_OBSERVABLES,
    FIVE_D_CHANNEL_NAMES,
    IDENTIFIABLE_SEI_PARAMETER_NAMES,
    PRIOR_DOMINATED_WEAK_PARAMETER_NAMES,
    TrackAClosedLoopCoordinator,
    TrackASeiBeliefState,
    TrackASeiParticleFilter,
    aggregate_track_a_update,
    prepare_track_a_ensemble,
    run_track_a_interval,
    run_track_a_particle,
)
from identification_7d.prior import PARAMETER_ORDER
from twin.posterior import TwinEstimator


P2D_STATE_KEYS = [
    "soh",
    "resistance_ohm",
    "temperature_k",
    "throughput_ah",
    "lli_pct",
    "lam_ne_pct",
    "lam_pe_pct",
    "soh_trend",
    "resistance_trend",
]
FEATURE_NAMES = [*P2D_STATE_KEYS, "uncertainty_score"]
UNCERTAINTY_SCALES = {
    "soh": 12.0,
    "resistance_ohm": 0.04,
    "temperature_k": 8.0,
    "throughput_ah": 500.0,
    "lli_pct": 8.0,
    "lam_ne_pct": 6.0,
    "lam_pe_pct": 5.0,
    "soh_trend": 0.05,
    "resistance_trend": 0.002,
}
PROCESS_NOISE = {
    "soh": 0.3,
    "resistance_ohm": 0.001,
    "temperature_k": 0.2,
    "throughput_ah": 0.05,
    "lli_pct": 0.15,
    "lam_ne_pct": 0.15,
    "lam_pe_pct": 0.15,
    "soh_trend": 0.03,
    "resistance_trend": 0.0001,
    "uncertainty_score": 0.0,
}

# Realistic Jacobian sensitivity pattern aligned with 100-cycle precheck 47609/47610.
_SYNTHETIC_ANCHOR_OBS = {
    "mean_charge_time_s": 3340.08,
    "mean_return_discharge_time_s": 2884.96,
    "cv_time_fraction": 0.17886,
    "charge_time_drift_s": 0.12,
    "min_return_voltage_v": 3.3017,
    "end_discharge_capacity_ah": 3.15706,
    "end_charge_capacity_ah": 2.81187,
    "early_cv_fraction": 0.0,
}
_SYNTHETIC_SLOPES_LOG10 = {
    "mean_charge_time_s": (-0.9, 142.0),
    "mean_return_discharge_time_s": (-10.2, 15.8),
    "cv_time_fraction": (-0.00022, 0.035),
    "charge_time_drift_s": (-0.11, 18.9),
    "min_return_voltage_v": (-0.0115, -0.0287),
    "end_discharge_capacity_ah": (-0.0314, 0.0422),
    "end_charge_capacity_ah": (-0.0167, 0.0234),
    "early_cv_fraction": (0.0, 0.0),
}
_SEI_MODE = (-18.008423, -4.282255)


def _synthetic_mscc_observables(theta_log10: np.ndarray, *, interval_scale: float = 1.0) -> dict[str, float]:
    d0 = float(theta_log10[0]) - _SEI_MODE[0]
    d1 = float(theta_log10[1]) - _SEI_MODE[1]
    # Add realistic tiny (<1e-4 relative) weak-dim perturbation well below noise ruler.
    d5_tiny = 1e-6 * (float(theta_log10[5]) + 8.546775)
    out: dict[str, float] = {}
    for name in DEFAULT_TRACK_A_SEI_OBSERVABLES:
        s0, s1 = _SYNTHETIC_SLOPES_LOG10[name]
        out[name] = float(_SYNTHETIC_ANCHOR_OBS[name] + interval_scale * (s0 * d0 + s1 * d1 + 1e-3 * s0 * d5_tiny))
    return out


def _make_twin_estimator(seed: int = 7) -> TwinEstimator:
    return TwinEstimator(
        feature_names=FEATURE_NAMES,
        process_noise=PROCESS_NOISE,
        posterior_std_floor=1e-4,
        rng_seed=seed,
        n_particles=128,
        ess_threshold_ratio=0.5,
        uncertainty_scales=UNCERTAINTY_SCALES,
        uncertainty_scales_version="joule_p2d_test_scales_v1",
    )


def test_sei_filter_init_and_registered_prior_moments() -> None:
    assert tuple(IDENTIFIABLE_SEI_PARAMETER_NAMES) == (
        "sei_lithium_diffusivity",
        "inner_outer_sei_partial_molar_volume",
    )
    assert tuple(IDENTIFIABLE_SEI_PARAMETER_NAMES) + tuple(PRIOR_DOMINATED_WEAK_PARAMETER_NAMES) == tuple(
        PARAMETER_ORDER
    )
    # Default likelihood observables must omit duplicate mean_mscc_charge_time_s / capacity_fade_ah.
    assert "mean_mscc_charge_time_s" not in DEFAULT_TRACK_A_SEI_OBSERVABLES
    assert "capacity_fade_ah" not in DEFAULT_TRACK_A_SEI_OBSERVABLES
    assert set(DEFAULT_TRACK_A_SEI_OBSERVABLES).issubset(set(OBSERVABLE_NAMES))

    filt = TrackASeiParticleFilter(n_particles=64, seed=2026)
    belief = filt.initialize()

    assert belief.sei_particles_log10.shape == (64, 2)
    assert belief.weak_particles_log10.shape == (64, 5)
    assert np.allclose(belief.sei_weights.sum(), 1.0)
    assert belief.identifiable_subspace_only is True
    assert belief.weak_dimensions_contracted is False
    assert belief.parameter_truth_available is False
    assert belief.verdict_emitted is False
    assert belief.noise_calibrated_from_hardware is False

    # Stratified LHS weak draws closely match registered theoretical prior mean & std.
    for j in range(2, 7):
        assert belief.posterior_prior_std_ratio[j] == pytest.approx(1.0, abs=0.05)

    # fixed_prior_mode eliminates Monte Carlo nuisance on the 5 weak axes during P2D likelihood eval.
    fwd_mode = filt.sample_forward_particles(belief, weak_eval_policy="fixed_prior_mode")
    assert fwd_mode.shape == (64, 7)
    for col in range(2, 7):
        assert np.ptp(fwd_mode[:, col]) == pytest.approx(0.0, abs=1e-12)

    fwd_weak = filt.sample_forward_particles(belief, weak_eval_policy="independent_prior_draw")
    assert fwd_weak.shape == (64, 7)
    for col in range(2, 7):
        assert np.std(fwd_weak[:, col]) == pytest.approx(belief.posterior_std_log10[col], rel=1e-6)


def test_sei_posterior_contracts_across_intervals_without_shrinking_weak_dims() -> None:
    filt = TrackASeiParticleFilter(n_particles=128, seed=101, ess_threshold_ratio=0.6)
    belief = filt.initialize()

    theta_true = np.array(
        [-17.45, -4.12, -7.0, -10.0, -17.525828, -8.546775, -24.276558],
        dtype=np.float64,
    )
    weak_mean_init = belief.posterior_mean_log10[2:].copy()
    weak_std_init = belief.posterior_std_log10[2:].copy()
    prior_err0 = abs(belief.posterior_mean_log10[0] - theta_true[0])
    prior_err1 = abs(belief.posterior_mean_log10[1] - theta_true[1])

    std_trace_dim0 = [belief.posterior_std_log10[0]]
    std_trace_dim1 = [belief.posterior_std_log10[1]]

    cur = belief
    for step_idx in range(1, 4):
        pts = filt.sample_forward_particles(cur, weak_eval_policy="independent_prior_draw")
        preds = [
            {
                "particle_index": i,
                "status": "completed",
                "theta_log10": pts[i].tolist(),
                "y_obs": _synthetic_mscc_observables(pts[i], interval_scale=float(step_idx)),
            }
            for i in range(len(pts))
        ]
        obs = _synthetic_mscc_observables(theta_true, interval_scale=float(step_idx))
        cur, summary = filt.update(
            cur,
            observed_observables=obs,
            particle_predictions=preds,
            observation_source="real_rpt",
            resample=True,
        )
        assert summary["status"] == "updated"
        assert summary["weak_dimensions_contracted"] is False
        std_trace_dim0.append(cur.posterior_std_log10[0])
        std_trace_dim1.append(cur.posterior_std_log10[1])

        # Weak 5D moments & quantiles remain strictly uncontracted at every single step.
        assert np.allclose(cur.posterior_mean_log10[2:], weak_mean_init, atol=1e-12)
        assert np.allclose(cur.posterior_std_log10[2:], weak_std_init, atol=1e-12)
        assert np.all(cur.posterior_prior_std_ratio[2:] >= 0.95)
        assert np.all(cur.posterior_prior_std_ratio[2:] <= 1.05)

    # Identifiable 2 SEI parameters strictly contract and move closer to the synthetic target.
    assert cur.posterior_prior_std_ratio[0] < 0.65
    assert cur.posterior_prior_std_ratio[1] < 0.65
    assert abs(cur.posterior_mean_log10[0] - theta_true[0]) < 0.5 * prior_err0
    assert abs(cur.posterior_mean_log10[1] - theta_true[1]) < 0.5 * prior_err1
    assert std_trace_dim0[-1] < std_trace_dim0[0]
    assert std_trace_dim1[-1] < std_trace_dim1[0]

    # Joint 7D draws carry narrowed SEI posterior + uncontracted weak prior spread.
    draws = filt.sample_joint_7d_draws(cur, n_draws=128)
    assert draws.shape == (128, 7)
    for col in range(2, 7):
        assert np.std(draws[:, col]) / cur.prior_std_log10[col] >= 0.90


def test_zero_oracle_guard_source_gating_and_masked_5d_pulse_r() -> None:
    filt = TrackASeiParticleFilter(n_particles=32, seed=19)
    b0 = filt.initialize()
    pts = filt.sample_forward_particles(b0, weak_eval_policy="fixed_prior_mode")
    preds = [
        {
            "particle_index": i,
            "status": "completed",
            "theta_log10": pts[i].tolist(),
            "y_obs": _synthetic_mscc_observables(pts[i]),
            "end_5d": [100.0 * (_synthetic_mscc_observables(pts[i])["end_discharge_capacity_ah"] / 3.5), 0.041, 2.5 + 0.2 * i, 1.0, 0.5],
            "end_pulse_r": {
                "rate_c": 2.0,
                "prep_c_rate": 0.5,
                "nominal_soc_pct": 50.0,
                "rest1_s": 1800.0,
                "rest2_s": 600.0,
                "pulse_duration_s": 10.0,
                "resistance_ohm": 0.041 + 0.0005 * (pts[i, 1] - _SEI_MODE[1]),
                "mask": True,
                "source": "joule_sim",
            },
        }
        for i in range(len(pts))
    ]
    obs = _synthetic_mscc_observables(np.array([-17.6, -4.18, -7, -10, -17.5, -8.5, -24.2]))

    # 1. Surrogate / unspecified sources must be hard-rejected with zero state mutation.
    with pytest.raises(ValueError, match="observation_source"):
        filt.update(b0, observed_observables=obs, particle_predictions=preds, observation_source="surrogate")
    with pytest.raises(ValueError, match="observation_source"):
        filt.update(b0, observed_observables=obs, particle_predictions=preds, observation_source="unspecified")

    # 2. Oracle leakage keys must be hard-rejected.
    with pytest.raises(ValueError, match="Oracle field"):
        filt.update(
            b0,
            observed_observables={**obs, "negative_electrode_potential_v": 0.08},
            particle_predictions=preds,
            observation_source="real_rpt",
        )
    with pytest.raises(ValueError, match="Oracle field"):
        filt.update(
            b0,
            observed_observables={**obs, "l_sei": 5.2e-9},
            particle_predictions=preds,
            observation_source="real_rpt",
        )

    # 3. Masked missing LLI/LAM (mask=False, NaN) contributes zero likelihood; toggling mask=True changes weights.
    b_masked, sum_masked = filt.update(
        b0,
        observed_observables=obs,
        particle_predictions=preds,
        observation_source="real_rpt",
        observed_5d=[90.2, 0.0412, float("nan"), float("nan"), float("nan")],
        observed_5d_mask=[False, True, False, False, False],
        resample=False,
    )
    b_nomask, sum_nomask = filt.update(
        b0,
        observed_observables=obs,
        particle_predictions=preds,
        observation_source="real_rpt",
        observed_5d=[90.2, 0.0412, 999.0, 999.0, 999.0],
        observed_5d_mask=[False, True, False, False, False],
        resample=False,
    )
    assert np.allclose(b_masked.sei_weights, b_nomask.sei_weights)
    assert "end_5d_lli_pct" not in sum_masked["likelihood_channels"]
    assert "end_5d_r_ohm" in sum_masked["likelihood_channels"]

    # 4. Mismatched pulse protocol (e.g. VITO 1C/30s vs Joule 2C/10s) must be rejected cleanly.
    with pytest.raises(ValueError, match="pulse"):
        filt.update(
            b0,
            observed_observables=obs,
            particle_predictions=preds,
            observation_source="real_rpt",
            observed_pulse_r={
                "rate_c": 1.0,
                "prep_c_rate": 0.5,
                "nominal_soc_pct": 50.0,
                "rest1_s": 1800.0,
                "rest2_s": 600.0,
                "pulse_duration_s": 30.0,
                "resistance_ohm": 0.042,
                "mask": True,
                "source": "vito_exp",
            },
        )

    # 5. Partial forward solver failures drop failed rows cleanly; all failed raises RuntimeError.
    partial_preds = [dict(p) for p in preds]
    partial_preds[0] = {"particle_index": 0, "status": "solver_failure", "theta_log10": pts[0].tolist(), "y_obs": None}
    b_part, sum_part = filt.update(
        b0,
        observed_observables=obs,
        particle_predictions=partial_preds,
        observation_source="real_rpt",
        resample=False,
    )
    assert b_part.sei_weights[0] == 0.0
    assert sum_part["failed_particle_indices"] == [0]

    all_failed = [{"particle_index": i, "status": "solver_failure", "theta_log10": pts[i].tolist(), "y_obs": None} for i in range(len(pts))]
    with pytest.raises(RuntimeError, match="completed"):
        filt.update(b0, observed_observables=obs, particle_predictions=all_failed, observation_source="real_rpt")

    # 6. end_qv mask=False ignores end_qv even if garbage; mask=True activates end_qv_voltage_rmse_v.
    q_grid = np.linspace(0.0, 0.9, 100, dtype=np.float32)
    qv_preds = [
        {
            **p,
            "end_qv": np.column_stack(
                [q_grid, np.full(100, 0.70 + 0.02 * (pts[i, 0] - _SEI_MODE[0]), dtype=np.float32)]
            ).tolist(),
        }
        for i, p in enumerate(preds)
    ]
    obs_qv = np.column_stack([q_grid, np.full(100, 0.71, dtype=np.float32)])
    b_qv_off, sum_qv_off = filt.update(
        b0,
        observed_observables=obs,
        particle_predictions=qv_preds,
        observation_source="real_rpt",
        end_qv=np.full((100, 2), np.nan),
        end_qv_mask=False,
        resample=False,
    )
    b_qv_on, sum_qv_on = filt.update(
        b0,
        observed_observables=obs,
        particle_predictions=qv_preds,
        observation_source="real_rpt",
        end_qv=obs_qv,
        end_qv_mask=True,
        resample=False,
    )
    assert "end_qv_voltage_rmse_v" not in sum_qv_off["likelihood_channels"]
    assert "end_qv_voltage_rmse_v" in sum_qv_on["likelihood_channels"]
    assert not np.allclose(b_qv_off.sei_weights, b_qv_on.sei_weights)


def test_closed_loop_twin_coordinator_and_bitwise_checkpoint_roundtrip(tmp_path: Path) -> None:
    filt = TrackASeiParticleFilter(n_particles=64, seed=314)
    sei_b0 = filt.initialize()
    twin_est = _make_twin_estimator(seed=314)
    twin_b0 = twin_est.initialize(
        {
            "soh": 98.0,
            "resistance_ohm": 0.041,
            "temperature_k": 298.15,
            "throughput_ah": 100.0,
            "lli_pct": 2.0,
            "lam_ne_pct": 1.1,
            "lam_pe_pct": 0.7,
            "soh_trend": -0.02,
            "resistance_trend": 0.00005,
        }
    )
    eleven_d_ctx = {"cell_id": 8, "start_rpt_cycle": 200, "eps_s_n_eff": 0.61}

    coord = TrackAClosedLoopCoordinator(
        sei_filter=filt,
        sei_belief=sei_b0,
        twin_estimator=twin_est,
        twin_belief=twin_b0,
        eleven_d_context=eleven_d_ctx,
    )

    # Inter-RPT surrogate propagation widens Twin state belief without changing SEI posterior.
    sei_weights_before = coord.sei_belief.sei_weights.copy()
    twin_std_before = dict(coord.twin_belief.std)
    coord.propagate_surrogate_cycle(
        {**coord.twin_belief.mean, "soh": 97.6, "throughput_ah": 103.5, "lli_pct": 1.8}
    )
    assert np.allclose(coord.sei_belief.sei_weights, sei_weights_before)
    assert coord.twin_belief.mean["lli_pct"] >= 2.0  # monotonic LLI guard during predict
    assert coord.twin_belief.std["soh"] > twin_std_before["soh"]
    assert coord.twin_estimator.residual_model.update_counts_by_source == {}

    # Real RPT interval assimilation narrows SEI 2D, preserves weak 5D, clamps monotonic anchors.
    theta_true = np.array([-17.55, -4.15, -7, -10, -17.5, -8.5, -24.2], dtype=np.float64)
    pts = coord.sei_filter.sample_forward_particles(coord.sei_belief, weak_eval_policy="independent_prior_draw")
    preds = [
        {
            "particle_index": i,
            "status": "completed",
            "theta_log10": pts[i].tolist(),
            "y_obs": _synthetic_mscc_observables(pts[i]),
            "p2d_state": {
                "soh": 100.0 * (_synthetic_mscc_observables(pts[i])["end_discharge_capacity_ah"] / 3.5),
                "resistance_ohm": 0.0425,
                "temperature_k": 298.15,
                "throughput_ah": 450.0,
                "lli_pct": 3.5,
                "lam_ne_pct": 1.8,
                "lam_pe_pct": 1.0,
                "soh_trend": -0.025,
                "resistance_trend": 0.00006,
            },
        }
        for i in range(len(pts))
    ]
    report = coord.assimilate_rpt_interval(
        observed_observables=_synthetic_mscc_observables(theta_true),
        particle_predictions=preds,
        observation_source="real_p2d_anchor",
        observed_p2d_state={"soh": 90.0, "resistance_ohm": 0.043, "lli_pct": 4.0},
        observed_p2d_std={"soh": 0.25, "resistance_ohm": 0.0005, "lli_pct": 0.15},
    )
    assert report["sei_update"]["weak_dimensions_contracted"] is False
    assert coord.sei_belief.posterior_prior_std_ratio[0] < 0.85
    assert coord.twin_belief.anchors["lli_pct"] >= 3.8
    assert coord.twin_estimator.residual_model.update_counts_by_source == {"real_p2d_anchor": 1}
    # 11D context remains completely untouched by 7D interval updates.
    assert coord.eleven_d_context == {"cell_id": 8, "start_rpt_cycle": 200, "eps_s_n_eff": 0.61}

    # Full serialization & reload preserves RNG bit_generator state and produces identical draws.
    ckpt_path = tmp_path / "track_a_checkpoint.json"
    coord.save_checkpoint(ckpt_path)
    reloaded = TrackAClosedLoopCoordinator.load_checkpoint(ckpt_path)
    draws_a = coord.sei_filter.sample_joint_7d_draws(coord.sei_belief, n_draws=16)
    draws_b = reloaded.sei_filter.sample_joint_7d_draws(reloaded.sei_belief, n_draws=16)
    assert np.allclose(draws_a, draws_b)
    twin_ctx_a = coord.twin_estimator.sample_episode_context(coord.twin_belief)
    twin_ctx_b = reloaded.twin_estimator.sample_episode_context(reloaded.twin_belief)
    assert twin_ctx_a == pytest.approx(twin_ctx_b)


def test_real_47609_100c_fd_samples_separate_sei_vs_weak_likelihood() -> None:
    samples_path = ROOT / "results/MSCC/mscc_7d_precheck_40_100c/precheck_samples.json"
    if not samples_path.is_file():
        pytest.skip("47609/47610 100c precheck_samples.json not present locally")
    rows = json.loads(samples_path.read_text(encoding="utf-8"))
    cell1_fd = [
        r for r in rows
        if r.get("status") == "completed" and r.get("sample_role") in {"anchor", "fd_plus", "fd_minus"}
    ]
    assert len(cell1_fd) == 15

    # Using actual 100-cycle P2D anchor & FD perturbations on cell 1 RPT200:
    # Weak-dim perturbations (idx 2..6) match anchor observables identically -> high uniform weights,
    # whereas extreme SEI FD perturbations (idx 0, 1) get cleanly penalized when targeting anchor.
    anchor = next(r for r in cell1_fd if r["sample_role"] == "anchor")
    filt = TrackASeiParticleFilter(n_particles=len(cell1_fd), seed=1)
    b0 = TrackASeiBeliefState.from_particle_array(
        particles_log10=np.asarray([r["theta_log10"] for r in cell1_fd], dtype=np.float64),
        prior_specs=filt.prior_specs,
        observable_names=DEFAULT_TRACK_A_SEI_OBSERVABLES,
        obs_noise_scales=filt.obs_noise_scales,
        weak_eval_policy="joint_prior_draw",
    )
    b1, summary = filt.update(
        b0,
        observed_observables=anchor["y_obs"],
        particle_predictions=cell1_fd,
        observation_source="real_p2d_anchor",
        resample=False,
    )
    assert summary["status"] == "updated"
    # Identify fd_plus/fd_minus rows for dim 0 (SEI D_s) vs dim 4 (positive_lam_rate=0):
    idx_dim0_plus = next(i for i, r in enumerate(cell1_fd) if r["sample_role"] == "fd_plus" and r["perturbed_param_index"] == 0)
    idx_dim1_minus = next(i for i, r in enumerate(cell1_fd) if r["sample_role"] == "fd_minus" and r["perturbed_param_index"] == 1)
    idx_dim4_plus = next(i for i, r in enumerate(cell1_fd) if r["sample_role"] == "fd_plus" and r["perturbed_param_index"] == 4)
    assert b1.sei_weights[idx_dim4_plus] > b1.sei_weights[idx_dim0_plus]
    assert b1.sei_weights[idx_dim4_plus] > b1.sei_weights[idx_dim1_minus]
    assert b1.weak_dimensions_contracted is False


def test_sharded_prepare_worker_aggregate_and_cli_smoke(tmp_path: Path) -> None:
    class _FakeResult:
        def __init__(self, rec: dict[str, Any]) -> None:
            self._rec = rec

        def as_record(self) -> dict[str, Any]:
            return dict(self._rec)

    class _FakeEngine:
        def __init__(self, theta_log10: list[float]) -> None:
            self.theta = np.asarray(theta_log10, dtype=np.float64)
            self._zero_anchor_discharge_capacity_ah = 3.15417

        def run_cycle(self, action: list[float]) -> _FakeResult:
            obs = _synthetic_mscc_observables(self.theta)
            return _FakeResult(
                {
                    "status": "completed",
                    "terminal_reason": "mscc_charge_and_return_discharge_complete",
                    "action": list(action),
                    "charge_time_s": obs["mean_charge_time_s"],
                    "mscc_charge_time_s": obs["mean_charge_time_s"],
                    "return_discharge_time_s": obs["mean_return_discharge_time_s"],
                    "observation": {"terminal_voltage_v": obs["min_return_voltage_v"], "temperature_k": 298.15},
                    "trajectory": [{"phase": "tail_cv", "control": "CV", "duration_s": obs["cv_time_fraction"] * obs["mean_charge_time_s"]}],
                }
            )

        def run_0p1c_capacity_qv_diagnostic(self) -> dict[str, Any]:
            obs = _synthetic_mscc_observables(self.theta)
            return {
                "status": "completed",
                "discharge_capacity_ah": obs["end_discharge_capacity_ah"],
                "charge_capacity_ah": obs["end_charge_capacity_ah"],
                "nominal_soh": obs["end_discharge_capacity_ah"] / 3.5,
                "qv_summary": {"mean_v": 3.7, "std_v": 0.3},
                "trajectory": [],
            }

    target_obs = _synthetic_mscc_observables(np.array([-17.5, -4.15, -7, -10, -17.5, -8.5, -24.2]))
    target_path = tmp_path / "target_obs.json"
    target_path.write_text(
        json.dumps({"observation_source": "real_p2d_anchor", "observables": target_obs}),
        encoding="utf-8",
    )

    seq_dir = tmp_path / "seq_out"
    seq_report = run_track_a_interval(
        output_dir=seq_dir,
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        action=[1.5, 1.0, 0.75, 0.5],
        cycles=3,
        n_particles=12,
        seed=9,
        target_observation={"observation_source": "real_p2d_anchor", "observables": target_obs},
        engine_builder=lambda sample: _FakeEngine(sample["theta_log10"]),
    )

    sharded_dir = tmp_path / "sharded_out"
    prep = prepare_track_a_ensemble(
        output_dir=sharded_dir,
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        action=[1.5, 1.0, 0.75, 0.5],
        cycles=3,
        n_particles=12,
        seed=9,
    )
    assert prep["status"] == "design_prepared"
    for idx in range(12):
        run_track_a_particle(
            output_dir=sharded_dir,
            particle_index=idx,
            engine_builder=lambda sample: _FakeEngine(sample["theta_log10"]),
        )
    agg_report = aggregate_track_a_update(
        output_dir=sharded_dir,
        target_observation_path=target_path,
    )
    assert np.allclose(agg_report["posterior_mean_log10"], seq_report["posterior_mean_log10"])
    assert np.allclose(agg_report["posterior_std_log10"], seq_report["posterior_std_log10"])
    assert agg_report["weak_dimensions_contracted"] is False
    assert (sharded_dir / "track_a_checkpoint.json").is_file()

    # Verify --init-twin initialization persists TwinEstimator + ResidualModel through sharded aggregate.
    sharded_twin_dir = tmp_path / "sharded_twin_out"
    prepare_track_a_ensemble(
        output_dir=sharded_twin_dir,
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        action=[1.5, 1.0, 0.75, 0.5],
        cycles=3,
        n_particles=6,
        seed=9,
        init_twin=True,
        twin_init_soh=90.0,
    )
    for idx in range(6):
        run_track_a_particle(
            output_dir=sharded_twin_dir,
            particle_index=idx,
            engine_builder=lambda sample: _FakeEngine(sample["theta_log10"]),
        )
    twin_agg = aggregate_track_a_update(
        output_dir=sharded_twin_dir,
        target_observation={
            "observation_source": "real_p2d_anchor",
            "observables": target_obs,
            "observed_p2d_state": {"soh": 89.2, "temperature_k": 298.15},
        },
    )
    assert twin_agg["twin_update"] is not None
    assert twin_agg["twin_update"]["rpt_count"] == 1

    # Overwrite guard and fail-fast validation before slow engine execution.
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_track_a_ensemble(
            output_dir=sharded_dir,
            cell_id=8,
            start_rpt_cycle=200,
            end_rpt_cycle=300,
            action=[1.5, 1.0, 0.75, 0.5],
            cycles=3,
        )
    with pytest.raises(ValueError, match="target_observation"):
        run_track_a_interval(
            output_dir=tmp_path / "missing_obs_failfast",
            cell_id=8,
            start_rpt_cycle=200,
            end_rpt_cycle=300,
            action=[1.5, 1.0, 0.75, 0.5],
            cycles=3,
        )
    assert not (tmp_path / "missing_obs_failfast").exists()

    # CLI --dry-run executes cleanly without side effects.
    dry_dir = tmp_path / "cli_dry"
    env = {**os.environ, "PYTHONPATH": f"{SRC_DIR}:{ROOT}"}
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/joule_mj1_mscc_track_a.py"),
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
            "5",
            "--n-particles",
            "16",
            "--output-dir",
            str(dry_dir),
            "--dry-run",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    dry_payload = json.loads(proc.stdout)
    assert dry_payload["status"] == "dry_run"
    assert not dry_dir.exists()


def test_infer_adjacent_rpt_track_a_seven_d_from_prior_and_checkpoint(tmp_path):
    from types import SimpleNamespace

    from identification_7d.mscc_precheck import extract_mscc_external_observables
    from identification_7d.mscc_track_a import infer_adjacent_rpt_track_a_seven_d
    from identification_7d.prior import DEFAULT_PRIOR_PATH, PARAMETER_ORDER, load_li2025_7d_prior

    specs = {s.name: s for s in load_li2025_7d_prior(DEFAULT_PRIOR_PATH)}
    weak_names = (
        "dead_lithium_decay_constant",
        "plating_rate_constant",
        "positive_lam_rate",
        "negative_lam_rate",
        "negative_cracking_rate_factor",
    )

    from_prior = infer_adjacent_rpt_track_a_seven_d(
        prior_config_path=DEFAULT_PRIOR_PATH,
        seven_d_mode="posterior_mean",
        weak_eval_policy="fixed_prior_mode",
        n_particles=16,
        seed=7,
    )
    assert from_prior["seven_d_source"] == "track_a"
    assert from_prior["seven_d_source_kind"] == "track_a_registered_7d_prior"
    assert from_prior["identifiable_subspace_only"] is True
    assert from_prior["weak_dimensions_contracted"] is False
    assert from_prior["noise_calibrated_from_hardware"] is False
    assert from_prior["parameter_truth_available"] is False
    assert from_prior["verdict_emitted"] is False
    assert len(from_prior["seven_d_log10"]) == 7
    for name in weak_names:
        idx = PARAMETER_ORDER.index(name)
        assert from_prior["seven_d_log10"][idx] == pytest.approx(specs[name].mode)

    class _FakeInferEngine:
        def __init__(self, theta_log10: np.ndarray):
            self.obs = _synthetic_mscc_observables(np.asarray(theta_log10, dtype=float))
            self.idx = 0

        def run_cycle(self, action):
            drift = float(self.obs["charge_time_drift_s"])
            chg_s = float(self.obs["mean_charge_time_s"]) + (self.idx - 1) * 0.5 * drift
            self.idx += 1
            rec = {
                "status": "completed",
                "completed": True,
                "termination_reason": "cycle_completed",
                "charge_time_s": chg_s,
                "mscc_charge_time_s": chg_s,
                "return_discharge_time_s": float(self.obs["mean_return_discharge_time_s"]),
                "early_cv_triggered": False,
                "observation": {"terminal_voltage_v": float(self.obs["min_return_voltage_v"])},
                "trajectory": [
                    {
                        "control": "CV",
                        "phase": "cv",
                        "duration_s": float(self.obs["cv_time_fraction"]) * chg_s,
                        "termination_kind": "CurrentTermination",
                    }
                ],
            }
            return SimpleNamespace(
                completed=True,
                termination_reason="cycle_completed",
                as_record=lambda: rec,
            )

        def run_0p1c_capacity_qv_diagnostic(self):
            return {
                "status": "completed",
                "discharge_capacity_ah": float(self.obs["end_discharge_capacity_ah"]),
                "charge_capacity_ah": float(self.obs["end_charge_capacity_ah"]),
                "qv_summary": {"mean_v": 3.7, "std_v": 0.3},
            }

    run_dir = tmp_path / "track_a_run"
    target_theta = np.array(
        [
            -17.45,
            -4.12,
            specs["dead_lithium_decay_constant"].mode,
            specs["plating_rate_constant"].mode,
            specs["positive_lam_rate"].mode,
            specs["negative_lam_rate"].mode,
            specs["negative_cracking_rate_factor"].mode,
        ],
        dtype=np.float64,
    )
    target_engine = _FakeInferEngine(target_theta)
    target_obs = extract_mscc_external_observables(
        cycle_records=[target_engine.run_cycle([1.0, 1.0, 1.0, 0.75]).as_record() for _ in range(3)],
        end_0p1c_diagnostic=target_engine.run_0p1c_capacity_qv_diagnostic(),
        start_capacity_ah=3.5,
    )
    run_track_a_interval(
        output_dir=run_dir,
        cell_id=8,
        start_rpt_cycle=200,
        end_rpt_cycle=300,
        action=[1.0, 1.0, 1.0, 0.75],
        cycles=3,
        n_particles=16,
        seed=17,
        target_observation={"observation_source": "real_p2d_anchor", "observables": target_obs},
        engine_builder=lambda sample: _FakeInferEngine(sample["theta_log10"]),
    )

    from_ckpt = infer_adjacent_rpt_track_a_seven_d(
        track_a_checkpoint_path=run_dir / "track_a_checkpoint.json",
        seven_d_mode="posterior_mean",
        weak_eval_policy="fixed_prior_mode",
    )
    assert from_ckpt["seven_d_source"] == "track_a"
    assert from_ckpt["seven_d_source_kind"] == "track_a_checkpoint"
    assert from_ckpt["interval_count"] == 1
    assert from_ckpt["noise_scales_version"] == "uncalibrated_fisher_ruler_fallback"
    assert from_ckpt["noise_calibrated_from_hardware"] is False
    for name in weak_names:
        idx = PARAMETER_ORDER.index(name)
        assert from_ckpt["seven_d_log10"][idx] == pytest.approx(specs[name].mode)
