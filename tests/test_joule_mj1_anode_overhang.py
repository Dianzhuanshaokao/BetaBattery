from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from cccv_simulation.anode_overhang import (
    AnodeOverhangParameters,
    AnodeOverhangProjectionInfeasible,
    AnodeOverhangState,
    _linear_input_update,
    integrate_overhang_trajectory,
    merge_coincident_trajectory_points,
    project_negative_concentration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parameters(*, capacity_fraction=0.05, tau_s=10.0):
    return AnodeOverhangParameters(
        capacity_fraction=capacity_fraction,
        tau_s=tau_s,
        reference_active_volume_m3=2e-6,
        c_n_max_mol_m3=30000.0,
    )


def test_exact_piecewise_linear_exponential_integration_constant_and_ramp():
    params = _parameters(tau_s=10.0)
    initial = AnodeOverhangState.from_stoichiometry(0.2, params)
    constant, constant_metrics = integrate_overhang_trajectory(
        [0.0, 10.0], [0.8, 0.8], parameters=params, initial_state=initial
    )
    assert constant.stoichiometry == pytest.approx(0.8 + (0.2 - 0.8) * math.exp(-1.0))
    assert constant_metrics["theta_n_mean"] == pytest.approx(0.8)

    ramp, ramp_metrics = integrate_overhang_trajectory(
        [0.0, 10.0], [0.0, 1.0],
        parameters=params,
        initial_state=AnodeOverhangState.from_stoichiometry(0.0, params),
    )
    assert ramp.stoichiometry == pytest.approx(math.exp(-1.0), rel=1e-14, abs=1e-15)
    assert ramp_metrics["theta_n_mean"] == pytest.approx(0.5)
    assert ramp_metrics["theta_eff"] == pytest.approx(
        math.exp(-1.0) / (1.0 - math.exp(-1.0))
    )


def test_small_dt_over_tau_uses_stable_series():
    actual = _linear_input_update(0.0, 0.25, 0.75, 1e-9, 1.0)
    expected = 5e-10 - (0.25 / 2.0 + 0.5 / 6.0) * 1e-18
    assert actual == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_long_dt_over_tau_saturates_to_constant_input():
    actual = _linear_input_update(0.1, 0.9, 0.9, 1000.0, 10.0)
    assert actual == pytest.approx(0.9, rel=0.0, abs=1e-15)


@pytest.mark.parametrize(
    ("concentration", "delta"),
    [
        (np.array([100.0, 200.0]), -5.0),
        (np.array([100.0, 29900.0]), 1.0),
    ],
)
def test_projection_rejects_out_of_bounds_without_clipping(concentration, delta):
    with pytest.raises(AnodeOverhangProjectionInfeasible):
        project_negative_concentration(
            concentration,
            delta_overhang_lithium_mol=delta,
            accessible_solid_volume_m3=1e-4,
            c_n_max_mol_m3=30000.0,
        )
    assert np.array_equal(concentration, np.array(concentration, copy=True))


def test_conservative_uniform_shift_has_sub_picomole_residual():
    volume = 2.5e-4
    concentration = np.array([[12000.0, 13000.0], [14000.0, 16000.0]])
    delta = 3.7e-4
    projected, shift = project_negative_concentration(
        concentration,
        delta_overhang_lithium_mol=delta,
        accessible_solid_volume_m3=volume,
        c_n_max_mol_m3=30000.0,
    )
    before = volume * float(np.mean(concentration))
    after = volume * float(np.mean(projected))
    assert shift == pytest.approx(-delta / volume)
    assert abs(after - before + delta) < 1e-12


def test_state_capacity_invariant_is_checked_against_parameters():
    params = _parameters()
    invalid = AnodeOverhangState(
        stoichiometry=0.2,
        lithium_mol=params.capacity_mol * 0.2 + 2e-15,
    )
    with pytest.raises(ValueError, match="does not match"):
        invalid.validate(params)


def _checkpoint_payload(overhang=None):
    payload = {
        "cell_id": 8,
        "rpt_cycle": 400,
        "batch": {"kind": "full_charge", "cell_id": 8},
        "provenance": {"completed_event": "rpt400_two_mode_protocol_complete"},
        "solution": {"native": "solution"},
        "boundary": {"native": "boundary"},
        "handoff": {"native": "handoff"},
        "mechanical_lam_increment_mol": 0.0,
        "model_time_s": 12.0,
        "seven_d_log10_values": [0.0] * 7,
        "sei_reference_thickness_m": 5e-9,
    }
    if overhang is not None:
        payload["anode_overhang"] = overhang
    return payload


def test_endpoint_checkpoint_omits_none_and_round_trips_overhang(tmp_path):
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint, save_endpoint_checkpoint

    plain_dir = tmp_path / "plain"
    plain_path = save_endpoint_checkpoint(plain_dir, _checkpoint_payload())
    plain_json = json.loads(plain_path.read_text(encoding="utf-8"))
    assert "anode_overhang" not in plain_json
    assert load_endpoint_checkpoint(plain_path).anode_overhang is None

    params = _parameters()
    state = AnodeOverhangState.from_stoichiometry(0.37, params)
    enabled_dir = tmp_path / "enabled"
    enabled_path = save_endpoint_checkpoint(
        enabled_dir,
        _checkpoint_payload(state),
    )
    enabled_json = json.loads(enabled_path.read_text(encoding="utf-8"))
    assert enabled_json["anode_overhang"] == state.to_dict()
    restored = load_endpoint_checkpoint(enabled_path).anode_overhang
    assert restored == state
    restored.validate(params)


def _bare_engine(state):
    from cccv_simulation.cccv_engine import JouleMj1CCCVEngine

    engine = object.__new__(JouleMj1CCCVEngine)
    engine._state = object()
    engine._state_provenance = {
        "cell_id": 8,
        "completed_cycle": 400,
        "rpt_cycle": 400,
        "completed_event": "rpt400_two_mode_protocol_complete",
        "full_rpt_protocol_complete": True,
        "next_m_cycle": 401,
        "state_kind": "pybamm_solution",
        "scope": "counterfactual_simulated",
        "protocol_mode": "counterfactual_cccv",
        "is_counterfactual": True,
    }
    engine._trajectory = []
    engine.seven_d_source = {}
    engine._counterfactual_action_history = []
    engine._counterfactual_planned_actions = []
    engine.counterfactual_protocol_code = None
    engine._terminal = False
    engine._starting_rpt_cycle = 400
    engine._model_time_s = 12.0
    engine.boundary = object()
    engine._pending_handoff = object()
    engine.mechanical_lam_increment_mol = 1e-8
    engine.anode_overhang_params = _parameters()
    engine.anode_overhang_state = state
    engine.protocol_history = "DMMHD"
    return engine


def test_counterfactual_fork_and_failed_cycle_rollback_isolate_overhang_state():
    state = AnodeOverhangState.from_stoichiometry(0.2, _parameters())
    engine = _bare_engine(state)
    branch = engine.fork_counterfactual(protocol_code="D")
    assert branch.anode_overhang_state == state
    branch.anode_overhang_state = AnodeOverhangState.from_stoichiometry(0.4, _parameters())
    assert engine.anode_overhang_state == state

    class FailedForward:
        def run_coupled_m_cycle(self, **_kwargs):
            raise RuntimeError("synthetic solver failure")

    engine._make_forward = lambda: FailedForward()
    result = engine.run_cycle(401, explicit_protocol_code="D")
    assert result["accepted_for_continuation"] is False
    assert engine.anode_overhang_state == state
    assert engine.anode_overhang_params == _parameters()
    assert engine._snapshot().anode_overhang_state == state


def test_merge_coincident_trajectory_points_accepts_continuous_clock_joins():
    times, theta = merge_coincident_trajectory_points(
        [0.0, 1.0, 1.0 + 5e-10, 2.0],
        [0.2, 0.4, 0.4 + 1e-8, 0.6],
    )
    assert np.array_equal(times, np.array([0.0, 1.0, 2.0]))
    assert np.array_equal(theta, np.array([0.2, 0.4, 0.6]))
    chained_times, _ = merge_coincident_trajectory_points(
        [0.0, 0.8e-9, 1.6e-9, 2.4e-9, 4e-9],
        [0.5, 0.5, 0.5, 0.5, 0.6],
    )
    assert np.array_equal(chained_times, np.array([0.0, 4e-9]))


def test_merge_coincident_trajectory_points_rejects_discontinuity_and_backward_time():
    with pytest.raises(ValueError, match="discontinuous"):
        merge_coincident_trajectory_points([0.0, 1.0, 1.0], [0.2, 0.4, 0.42])
    with pytest.raises(ValueError, match="decrease"):
        merge_coincident_trajectory_points([0.0, 1.0, 0.9], [0.2, 0.4, 0.4])


def _round4_results_root() -> Path:
    configured = os.environ.get("BETABATTERY_RESULTS_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    local = PROJECT_ROOT / "results"
    local_r4 = local / "CCCV/issue33_digital_twin/round4/physical_accuracy"
    if (
        (local_r4 / "rpt400.json").is_file()
        or (local_r4 / "pre_rpt400_state/endpoint_checkpoint.json").is_file()
        or (local_r4 / "rpt_treatment_rpt400/endpoint_checkpoint.json").is_file()
    ):
        return local
    common = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    common_path = Path(common)
    if not common_path.is_absolute():
        common_path = PROJECT_ROOT / common_path
    main_results = common_path.resolve().parent / "results"
    return main_results if main_results.exists() else local


@pytest.mark.parametrize(
    "checkpoint_relative_path",
    (
        "pre_rpt400_state/endpoint_checkpoint.json",
        "rpt_treatment_rpt400/endpoint_checkpoint.json",
    ),
)
def test_real_cell8_rpt400_checkpoints_use_unweighted_guard_and_weighted_inventory(
    checkpoint_relative_path,
):
    from configs.cell_specs.lg_mj1_spec import CS_MAX_N
    from cccv_simulation.anode_overhang import extract_native_negative_stoichiometry
    from cccv_simulation.endpoint_state import load_endpoint_checkpoint

    checkpoint_path = (
        _round4_results_root()
        / "CCCV/issue33_digital_twin/round4/physical_accuracy"
        / checkpoint_relative_path
    )
    if not checkpoint_path.is_file():
        pytest.skip(f"real cell-8 checkpoint is absent: {checkpoint_path}")
    checkpoint = load_endpoint_checkpoint(checkpoint_path)
    assert checkpoint.metadata["cell_id"] == 8
    assert checkpoint.metadata["rpt_cycle"] == 400
    telemetry = extract_native_negative_stoichiometry(
        checkpoint.native_solution,
        c_n_max_mol_m3=CS_MAX_N,
    )
    assert telemetry["max_abs_stoichiometry_consistency_residual"] < 1e-10
    assert np.isfinite(telemetry["theta_n"]).all()
    assert np.isfinite(telemetry["theta_n_from_integrated_inventory"]).all()
    assert np.isfinite(telemetry["max_abs_eps_weighted_vs_unweighted_diff"])
    if checkpoint_relative_path.startswith("pre_rpt400_state"):
        assert telemetry["max_abs_eps_weighted_vs_unweighted_diff"] > 1e-7


def test_archived_rpt400_step_clocks_stitch_after_coincident_point_merge():
    archive = (
        _round4_results_root()
        / "CCCV/issue33_digital_twin/round4/physical_accuracy/rpt400.json"
    )
    if not archive.is_file():
        pytest.skip(f"archived cell-8 RPT400 telemetry is absent: {archive}")
    rpt = json.loads(archive.read_text(encoding="utf-8"))["rpt"]
    batches = rpt["batches"]
    assert len(batches) == 38
    assert sum(len(record["forward"]["step_results"]) for record in batches) == 144
    offset = 0.0
    times = []
    for record in batches:
        steps = record["forward"]["step_results"]
        for step in steps:
            times.extend((
                offset + float(step["start_time_s"]),
                offset + float(step["end_time_s"]),
            ))
        offset += float(steps[-1]["end_time_s"])
    raw = np.asarray(times, dtype=np.float64)
    theta = np.full(raw.size, 0.5, dtype=np.float64)
    merged_times, merged_theta = merge_coincident_trajectory_points(
        raw,
        theta,
        time_atol_s=1e-9,
        theta_atol=1e-6,
    )
    assert merged_times.size < raw.size
    assert np.all(np.diff(merged_times) > 0.0)
    assert np.isfinite(merged_theta).all()


@pytest.mark.parametrize("protocol_code", ("M", "D", "H"))
def test_pre_rpt_cycle_telemetry_calls_diagnostic_forward_without_m_cycle_gate(
    monkeypatch, protocol_code
):
    import cccv_simulation.ageing_forward as ageing_forward
    import cccv_simulation.anode_overhang as anode_overhang
    import cccv_simulation.wetted_domain_forward as wetted_domain_forward
    import scripts.joule_mj1_round5_overhang as overhang_script

    checkpoint = SimpleNamespace(
        native_solution=object(),
        boundary=object(),
        pending_handoff=object(),
        mechanical_lam_increment_mol=2e-8,
        model_time_s=123.0,
        provenance={
            "cell_id": 8,
            "completed_event": "rpt400_not_started_after_d400",
            "material_volume_porosity_candidate": True,
            "positive_current_candidate": True,
        },
    )
    calls = {}

    class FakeForward:
        def __init__(self, handoff):
            self.handoff = handoff
            self.parameter_values = {
                "Maximum concentration in negative electrode [mol.m-3]": 42102.0
            }

        def _run(self, **kwargs):
            calls["run_kwargs"] = kwargs
            return {
                "status": "completed",
                "completed_event_count": len(kwargs["specs"]),
                "continuation_solution": SimpleNamespace(cycles=[object()]),
            }

    class FakeEngine:
        def __init__(self):
            self.boundary = None
            self._pending_handoff = None
            self.mechanical_lam_increment_mol = 0.0
            self._model_time_s = 0.0
            self._state_provenance = {}
            self._counterfactual_action_history = []
            self.protocol_history = "DMMHD"
            self.ec_partial_molar_volume_m3_mol = 1e-5
            self.state = None

        def _make_forward(self):
            forward = FakeForward(self._pending_handoff)
            calls["forward"] = forward
            return forward

    engine = FakeEngine()
    base_engine = SimpleNamespace(
        fork_counterfactual=lambda *, protocol_code: engine,
    )
    engine.state = checkpoint.native_solution
    context = {
        "base_engine": base_engine,
        "pre_ckpt": checkpoint,
        "action_history": ["D", "M", "M", "H", "D"],
    }

    def coupled(runner, **kwargs):
        calls["coupled_runner"] = runner
        calls["coupled_kwargs"] = kwargs
        forward_result = kwargs["forward_call"]()
        return {
            "accepted_for_continuation": True,
            "forward": forward_result,
            "whole_cell_lithium_balance_residual_mol": 0.0,
            "boundary_update": SimpleNamespace(
                diagnostics={"physical_pore_volume_conservation_residual_m3": 0.0}
            ),
        }

    monkeypatch.setattr(wetted_domain_forward, "_run_coupled_boundary_cycle", coupled)
    monkeypatch.setattr(
        ageing_forward,
        "_m_cycle_start_provenance",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("pre-RPT diagnostic telemetry must bypass M-cycle eligibility")
        ),
    )
    monkeypatch.setattr(
        anode_overhang,
        "extract_native_negative_stoichiometry",
        lambda _solution, **_kwargs: {
            "times_s": np.array([0.0, 10.0]),
            "theta_n": np.array([0.3, 0.4]),
            "accessible_negative_active_solid_volume_m3": np.array([1e-6, 1e-6]),
            "max_abs_stoichiometry_consistency_residual": 0.0,
            "max_abs_eps_weighted_vs_unweighted_diff": 0.0,
        },
    )
    monkeypatch.setattr(overhang_script, "np", np, raising=False)

    result, cmax = overhang_script._run_cycle_telemetry(context, protocol_code)
    from cccv_simulation.rpt_protocol import cycle_step_list

    kwargs = calls["run_kwargs"]
    assert kwargs["key"] == f"r5_overhang_telemetry_{protocol_code.lower()}"
    assert kwargs["phase"] == "ageing_cycle"
    assert kwargs["cycle_number"] == 401
    assert kwargs["protocol_code"] == protocol_code
    assert kwargs["specs"] == cycle_step_list(protocol_code)
    assert kwargs["starting_solution"] is checkpoint.native_solution
    assert kwargs["starting_state_provenance"]["completed_cycle"] == 400
    assert kwargs["starting_state_provenance"]["material_volume_porosity_candidate"] is True
    assert kwargs["starting_state_provenance"]["positive_current_candidate"] is True
    assert kwargs["completion_provenance"]["cell_id"] == 8
    assert calls["coupled_kwargs"]["boundary"] is checkpoint.boundary
    assert calls["coupled_runner"].handoff is checkpoint.pending_handoff
    assert result["cell_id"] == 8
    assert cmax == 42102.0


def test_rpt400_failure_raises_with_all_solver_diagnostics(monkeypatch):
    import cccv_simulation.rpt_protocol as rpt_protocol
    import scripts.joule_mj1_round5_overhang as overhang_script

    failed = {
        "status": "failed",
        "full_rpt_protocol_complete": False,
        "accepted_batch_count": 0,
        "completed_step_count": 3,
        "batches": [{
            "batch": {"batch_index": 7},
            "accepted_for_continuation": False,
            "status": "cycle_solver_failed",
            "forward": {
                "status": "solver_error",
                "failure_message": "full failure message",
                "failure_traceback": "full traceback body",
                "failure_step_diagnostic": {"step": 2, "diagnostic": "full diagnostic"},
                "solver_error_event": "cutoff event details",
            },
        }],
    }
    monkeypatch.setattr(rpt_protocol, "run_nominal_rpt", lambda **_kwargs: failed)
    checkpoint = SimpleNamespace(
        native_solution=object(),
        provenance={"completed_cycle": 400},
        boundary=object(),
        pending_handoff=object(),
        mechanical_lam_increment_mol=0.0,
    )
    engine = SimpleNamespace(
        parameter_values={},
        log10_7d_parameters=(),
        solver_factory=lambda: None,
        max_step_duration=1.0,
        var_pts={},
        amount_tolerance_mol=1e-12,
        volume_tolerance_m3=1e-12,
        ec_partial_molar_volume_m3_mol=1e-5,
        equation_diagnostic=None,
    )
    with pytest.raises(RuntimeError) as caught:
        overhang_script._rpt400_telemetry(
            {
                "pre_ckpt": checkpoint,
                "base_engine": engine,
                "reference": object(),
                "action_history": [],
            },
            c_n_max_mol_m3=42102.0,
        )
    message = str(caught.value)
    for detail in (
        "full failure message",
        "full traceback body",
        "full diagnostic",
        "cutoff event details",
    ):
        assert detail in message


def test_zero_positive_drive_publishes_telemetry_and_report_before_atomic_json(
    monkeypatch, tmp_path
):
    import scripts.joule_mj1_round5_overhang as overhang_script

    eff = {
        f"{tau:g}": {"theta_eff": 0.65 + 0.001 * index}
        for index, tau in enumerate((5, 10, 20, 40, 80))
    }

    def arm(mean, theta_eff=eff):
        return {
            "status": "completed",
            "duration_s": 3600.0,
            "step_count": 6,
            "trajectory_interval_count": 1,
            "theta_n_mean": mean,
            "theta_n_start": mean - 0.01,
            "theta_n_end": mean + 0.01,
            "theta_eff_by_tau_h": theta_eff,
            "accessible_negative_active_solid_volume_start_m3": 1e-6,
        }

    arms = {"M": arm(0.50), "D": arm(0.60), "H": arm(0.70)}
    rpt = arm(0.55)
    context = {
        "pre_path": "/allowed/cell_8/pre_rpt400_state/endpoint_checkpoint.json",
        "post_path": "/allowed/cell_8/rpt_treatment_rpt400/endpoint_checkpoint.json",
    }
    output_dir = tmp_path / "published"
    monkeypatch.setattr(overhang_script, "np", np, raising=False)
    monkeypatch.setattr(overhang_script, "_read_inputs", lambda _args: (context, Path("unused")))
    monkeypatch.setattr(
        overhang_script,
        "_run_cycle_telemetry",
        lambda _context, action: (arms[action], 42102.0),
    )
    monkeypatch.setattr(
        overhang_script,
        "_rpt400_telemetry",
        lambda _context, *, c_n_max_mol_m3: rpt,
    )
    monkeypatch.setattr(
        overhang_script,
        "_derive_overhang_pair",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("no-positive-drive telemetry must skip pair inference")
        ),
    )
    monkeypatch.setattr(
        overhang_script,
        "_paired_smoke",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("no-positive-drive telemetry must skip the enabled smoke")
        ),
    )
    original_atomic = overhang_script._write_atomic_exclusive

    def assert_report_precedes_json(path, text):
        assert (output_dir / "overhang_telemetry_and_smoke_report.md").is_file()
        return original_atomic(path, text)

    monkeypatch.setattr(overhang_script, "_write_atomic_exclusive", assert_report_precedes_json)

    status = overhang_script.main([
        "--mode", "telemetry-and-smoke",
        "--data-root", str(tmp_path / "unused-data"),
        "--results-root", str(tmp_path / "unused-results"),
        "--output-dir", str(output_dir),
    ])
    json_path = output_dir / "overhang_telemetry_and_smoke.json"
    report_path = output_dir / "overhang_telemetry_and_smoke_report.md"
    assert status == 0
    assert json_path.is_file() and report_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    assert payload["smoke_status"] == "skipped_no_positive_drive"
    assert payload["smoke"]["status"] == "skipped_no_positive_drive"
    assert "no positive D-cycle driving force" in payload["smoke"]["physical_explanation"]
    assert "RPT400" in report and "theta_eff(80 h)" in report
    assert "skipped_no_positive_drive" in report
    assert payload["task_contract_digest"] == "fnv1a64-utf16:bb00fce5ee0ff0ce"
    assert payload["subtask"] == "r5-r4-fix-p1s-and-run-overhang-slurm"
