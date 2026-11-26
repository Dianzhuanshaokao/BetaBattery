from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _shared_tree(name: str) -> Path:
    """Resolve a shared tree (results/data) when running from an isolated worktree."""
    configured = os.environ.get(f"BETABATTERY_{name.upper()}_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--git-common-dir"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return (ROOT / name).resolve()
    common_path = Path(common)
    if not common_path.is_absolute():
        common_path = ROOT / common_path
    shared = common_path.resolve().parent / name
    return shared.resolve() if shared.exists() else (ROOT / name).resolve()


def _shared_results_dir() -> Path:
    return _shared_tree("results")


def _shared_data_dir() -> Path:
    return _shared_tree("data")


SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from identification_7d.mscc_precheck import (
    DEFAULT_OBS_NOISE_SCALES,
    FORBIDDEN_ORACLE_FIELDS,
    OBSERVABLE_NAMES,
    evaluate_mscc_7d_blind_recovery,
    evaluate_mscc_7d_identifiability,
    extract_mscc_external_observables,
    generate_mscc_7d_recovery_design,
    generate_mscc_7d_precheck_design,
    run_mscc_7d_precheck,
)
from mscc_simulation.mscc_engine import MSCC_ACTION_BOUNDS
from identification_7d.prior import PARAMETER_ORDER, load_li2025_7d_prior


class _FakeEngine:
    """Deterministic lightweight surrogate for JouleMj1MSCCEngine in unit tests."""

    def __init__(
        self,
        *,
        theta_tilde: np.ndarray,
        action: Sequence[float],
        sensitivity: np.ndarray,
        fail_status: str | None = None,
        early_cv: bool = False,
    ) -> None:
        self.theta_tilde = np.asarray(theta_tilde, dtype=np.float64)
        self.action = np.asarray(action, dtype=np.float64)
        self.sensitivity = sensitivity
        self.fail_status = fail_status
        self.early_cv = early_cv
        self.cycles = 0

    def run_cycle(self, action: Sequence[float]) -> dict[str, Any]:
        self.cycles += 1
        if self.fail_status is not None:
            return {
                "status": self.fail_status,
                "phase": "mscc_charge",
                "terminal_reason": f"mock_{self.fail_status}",
                "observation": None,
                "trajectory": (),
                "charge_time_s": 100.0,
                "preparation_time_s": 0.0,
                "mscc_charge_time_s": 100.0,
                "return_discharge_time_s": 0.0,
                "degradation": {"loss_increments_mol": {"sei": 1e-5}, "mechanical_lam_increment_mol": 1e-6},
            }

        signal = self.sensitivity @ self.theta_tilde
        charge_time_s = 3200.0 + 40.0 * signal[0] - 250.0 * float(np.mean(self.action)) + 5.0 * self.cycles
        cv_time_s = 420.0 + 18.0 * signal[1] + (150.0 if self.early_cv else 0.0)
        mscc_charge_s = charge_time_s - cv_time_s
        return_time_s = 2800.0 + 15.0 * signal[2]
        v_max = 4.2 if self.early_cv or signal[3] > -10.0 else 4.18
        v_min = 2.65 + 0.02 * signal[4]
        t_max = 299.5 + 1.5 * float(np.max(self.action)) + 0.3 * signal[5]
        return {
            "status": "completed",
            "phase": "mscc_cycle",
            "terminal_reason": "mscc_charge_and_return_discharge_complete",
            "observation": {
                "soc_fraction": 0.1,
                "terminal_voltage_v": v_min,
                "current_a": -3.5,
                "model_time_s": charge_time_s + return_time_s,
                "temperature_k": t_max,
            },
            "trajectory": (
                {"phase": "stage_1", "control": "CC", "terminal_voltage_v": 3.9, "temperature_k": 298.8, "duration_s": mscc_charge_s * 0.5, "termination_kind": "CustomTermination"},
                {
                    "phase": "stage_3" if self.early_cv else "stage_4",
                    "control": "CC",
                    "terminal_voltage_v": v_max,
                    "temperature_k": t_max,
                    "duration_s": mscc_charge_s * 0.5,
                    "termination_kind": "VoltageTermination" if self.early_cv else "CustomTermination",
                },
                {"phase": "tail_cv", "control": "CV", "terminal_voltage_v": 4.2, "temperature_k": t_max - 0.2, "duration_s": cv_time_s, "termination_kind": "CurrentTermination"},
                {"phase": "return_discharge_1c_to_10pct_soc", "control": "CC", "terminal_voltage_v": v_min, "temperature_k": t_max - 0.1, "duration_s": return_time_s, "termination_kind": "CustomTermination"},
            ),
            "charge_time_s": charge_time_s,
            "preparation_time_s": 0.0,
            "mscc_charge_time_s": charge_time_s,
            "return_discharge_time_s": return_time_s,
            "early_cv_triggered": self.early_cv,
            # Internal oracle fields that external observable extraction MUST strip/ignore.
            "degradation": {
                "loss_increments_mol": {"sei": 2e-5, "plated_lithium_mol": 1e-6},
                "mechanical_lam_increment_mol": 3e-6,
            },
        }

    def run_0p1c_capacity_qv_diagnostic(self) -> dict[str, Any]:
        signal = self.sensitivity @ self.theta_tilde
        dis_cap = 3.32 + 0.025 * signal[6]
        chg_cap = dis_cap + 0.008 + 0.004 * signal[0]
        return {
            "status": "completed",
            "phase": "endpoint_0p1c_diagnostic",
            "terminal_reason": "endpoint_0p1c_diagnostic_complete",
            "discharge_capacity_ah": dis_cap,
            "charge_capacity_ah": chg_cap,
            "capacity_fade_ah": 3.5 - dis_cap,
            "qv_summary": {
                "mean_v": 3.72 + 0.015 * signal[3],
                "std_v": 0.36 + 0.008 * signal[4],
            },
        }


def test_design_matrix_budget_regimes_and_split_isolation() -> None:
    split_payload = json.loads(
        (ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8")
    )
    dev_cells = set(split_payload["cell_ids"]["development"])
    non_dev_cells = set(split_payload["cell_ids"]["validation"]) | set(split_payload["cell_ids"]["test"])

    design = generate_mscc_7d_precheck_design(n_samples=40, seed=17, cycles_per_run=5)
    assert len(design["samples"]) == 40
    assert design["n_samples"] == 40
    assert tuple(design["parameter_order"]) == PARAMETER_ORDER
    assert len(design["prior_specs"]) == 7

    # Every cell comes strictly from development split.
    used_cells = {int(s["cell_id"]) for s in design["samples"]}
    assert used_cells <= dev_cells
    assert not (used_cells & non_dev_cells)

    # All 4 MSCC action regimes are covered and within MSCC_ACTION_BOUNDS.
    regimes = {s["action_regime"] for s in design["samples"]}
    assert len(regimes) >= 4
    specs = load_li2025_7d_prior()
    for sample in design["samples"]:
        action = sample["action"]
        assert len(action) == 4
        for val, (low, high) in zip(action, MSCC_ACTION_BOUNDS, strict=True):
            assert low <= val <= high
        theta = sample["theta_log10"]
        assert len(theta) == 7
        for val, spec in zip(theta, specs, strict=True):
            assert spec.lower <= val <= spec.upper

    # Check 15 central FD anchor runs (1 anchor + 7*2 coordinate perturbations).
    roles = [s["sample_role"] for s in design["samples"]]
    assert roles.count("anchor") == 1
    assert roles.count("fd_plus") == 7
    assert roles.count("fd_minus") == 7
    assert roles.count("lhs_regime") == 25

    with pytest.raises(ValueError, match="30.*50"):
        generate_mscc_7d_precheck_design(n_samples=12)
    with pytest.raises(ValueError, match="30.*50"):
        generate_mscc_7d_precheck_design(n_samples=64)


def test_external_observable_extractor_strips_engine_degradation_and_rejects_oracle_fields() -> None:
    specs = load_li2025_7d_prior()
    sens = np.eye(7, dtype=np.float64)
    engine = _FakeEngine(theta_tilde=np.zeros(7), action=[1.2, 1.0, 0.8, 0.6], sensitivity=sens, early_cv=True)
    cycle_records = [engine.run_cycle([1.2, 1.0, 0.8, 0.6]) for _ in range(3)]
    end_diag = engine.run_0p1c_capacity_qv_diagnostic()

    obs = extract_mscc_external_observables(
        cycle_records=cycle_records,
        end_0p1c_diagnostic=end_diag,
        start_capacity_ah=3.45,
    )
    assert tuple(obs.keys()) == OBSERVABLE_NAMES
    assert obs["early_cv_fraction"] == pytest.approx(1.0)
    assert obs["capacity_fade_ah"] == pytest.approx(3.45 - end_diag["discharge_capacity_ah"])
    for key in obs:
        assert key not in FORBIDDEN_ORACLE_FIELDS

    # Explicit oracle key in cycle record or external diagnostic dict must raise ValueError.
    poisoned_cycle = {**cycle_records[0], "negative_electrode_potential_v": -0.02}
    with pytest.raises(ValueError, match="Oracle"):
        extract_mscc_external_observables(
            cycle_records=[poisoned_cycle],
            end_0p1c_diagnostic=end_diag,
            start_capacity_ah=3.45,
        )

    poisoned_diag = {**end_diag, "delta_l_sei": 1e-8}
    with pytest.raises(ValueError, match="Oracle"):
        extract_mscc_external_observables(
            cycle_records=cycle_records,
            end_0p1c_diagnostic=poisoned_diag,
            start_capacity_ah=3.45,
        )


def test_fisher_identifiability_metrics_and_mocked_precheck_runner(tmp_path: Path) -> None:
    # Sensitivity matrix where dims 0..5 are well-excited and dim 6 is weak/collinear with dim 5.
    sens = np.array(
        [
            [0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.38],
            [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02],
        ],
        dtype=np.float64,
    )

    design = generate_mscc_7d_precheck_design(n_samples=40, seed=5, cycles_per_run=3)
    mode_vec = np.array([s["mode"] for s in design["prior_specs"]], dtype=np.float64)
    scale_vec = np.array([s["prior_std"] for s in design["prior_specs"]], dtype=np.float64)

    def fake_engine_builder(sample: Mapping[str, Any]) -> _FakeEngine:
        theta_tilde = (np.asarray(sample["theta_log10"], dtype=np.float64) - mode_vec) / scale_vec
        # Inject 1 protocol_infeasible + 1 early CV sample cleanly.
        idx = int(sample["sample_index"])
        return _FakeEngine(
            theta_tilde=theta_tilde,
            action=sample["action"],
            sensitivity=sens,
            fail_status="protocol_infeasible" if idx == 38 else None,
            early_cv=(idx == 39),
        )

    out_dir = tmp_path / "precheck_out"
    report = run_mscc_7d_precheck(
        n_samples=40,
        cycles_per_run=3,
        seed=5,
        output_dir=out_dir,
        engine_builder=fake_engine_builder,
    )

    assert (out_dir / "precheck_summary.json").is_file()
    assert (out_dir / "precheck_samples.json").is_file()
    assert report["parameter_truth_available"] is False
    assert report["verdict_emitted"] is False
    assert report["counts"]["total"] == 40
    assert report["counts"]["completed"] == 39
    assert report["counts"]["protocol_infeasible"] == 1
    assert report["counts"]["early_cv_triggered"] == 1

    ident = report["identifiability"]
    assert len(ident["per_parameter"]) == 7
    assert np.asarray(ident["fisher_matrix"]).shape == (7, 7)
    assert np.asarray(ident["collinearity_matrix"]).shape == (7, 7)
    assert ident["condition_number"] > 1.0
    assert ident["max_abs_offdiag_collinearity"] > 0.8  # dims 5 & 6 are strongly collinear

    snr_by_name = {entry["name"]: entry["snr"] for entry in ident["per_parameter"]}
    cr_by_name = {entry["name"]: entry["cr_bound_prior_ratio"] for entry in ident["per_parameter"]}
    assert snr_by_name[PARAMETER_ORDER[0]] > snr_by_name[PARAMETER_ORDER[6]]
    assert cr_by_name[PARAMETER_ORDER[0]] < cr_by_name[PARAMETER_ORDER[6]]

    # Refusing to overwrite existing output directory.
    with pytest.raises(FileExistsError):
        run_mscc_7d_precheck(
            n_samples=35,
            cycles_per_run=2,
            seed=5,
            output_dir=out_dir,
            engine_builder=fake_engine_builder,
        )

    # Also test standalone evaluator directly with explicit noise scales.
    re_eval = evaluate_mscc_7d_identifiability(
        report["sample_records"],
        prior_specs=design["prior_specs"],
        obs_noise_scales=DEFAULT_OBS_NOISE_SCALES,
    )
    assert re_eval["sensitivity_ruler_only"] is True
    assert len(re_eval["per_parameter"]) == 7


def test_cli_dry_run_and_candidate_cell_split_enforcement(tmp_path: Path, capsys: Any) -> None:
    import importlib.util

    # Non-development cell passed via candidate_cell_ids must be rejected.
    with pytest.raises(ValueError, match="development"):
        generate_mscc_7d_precheck_design(n_samples=35, candidate_cell_ids=[22])

    script_path = ROOT / "scripts" / "joule_mj1_mscc_7d_precheck.py"
    spec = importlib.util.spec_from_file_location("cli_mscc_7d_precheck", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    dry_out = tmp_path / "dry_precheck"
    rc = cli_mod.main(["--output-dir", str(dry_out), "--n-samples", "36", "--dry-run"])
    assert rc == 0
    assert not dry_out.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "dry_run_ready"
    assert payload["n_samples"] == 36
    assert payload["parameter_truth_available"] is False
    assert payload["verdict_emitted"] is False
    split_payload = json.loads(
        (ROOT / "configs/internal/sbi_0p1c_real_split.json").read_text(encoding="utf-8")
    )
    assert set(payload["candidate_cell_ids"]) <= set(split_payload["cell_ids"]["development"])


def test_real_engine_record_schema_and_builder_assembly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real_cycle = {
        "status": "completed",
        "phase": "mscc_cycle",
        "terminal_reason": "mscc_charge_and_return_discharge_complete",
        "observation": {
            "soc_fraction": 0.1,
            "terminal_voltage_v": 2.71,
            "current_a": -3.5,
            "model_time_s": 5000.0,
            "temperature_k": 298.15,
        },
        "trajectory": [
            {
                "phase": "cc_20_40",
                "termination_kind": "VoltageTermination",
                "handoff": {"l_sei": 5e-9},
                "dryout_observables": {"effective_wetted_fraction": 1.0},
                "boundary_update": {"accessible_fraction": 0.98},
                "mechanical_lam_increment_mol": 1e-8,
                "whole_cell_lithium_balance_residual_mol": 1e-11,
                "step_result": {
                    "control": "CC",
                    "phase": "cc_20_40",
                    "start_time_s": 0.0,
                    "end_time_s": 600.0,
                    "terminal_voltage_v": [3.6, 4.2],
                    "temperature_k": [],
                },
            },
            {
                "phase": "cv_4p2v_until_0p05c",
                "termination_kind": "CurrentTermination",
                "step_result": {
                    "control": "CV",
                    "phase": "cv_4p2v_until_0p05c",
                    "start_time_s": 0.0,
                    "end_time_s": 400.0,
                    "terminal_voltage_v": [4.2, 4.2],
                    "temperature_k": [],
                },
            },
            {
                "phase": "return_discharge_1c_to_10pct_soc",
                "termination_kind": "CustomTermination",
                "step_result": {
                    "control": "CC",
                    "phase": "return_discharge_1c_to_10pct_soc",
                    "start_time_s": 0.0,
                    "end_time_s": 2500.0,
                    "terminal_voltage_v": [4.15, 2.71],
                    "temperature_k": [],
                },
            },
        ],
        "charge_time_s": 1000.0,
        "mscc_charge_time_s": 600.0,
        "return_discharge_time_s": 2500.0,
        "degradation": {"mechanical_lam_increment_mol": 1e-8},
        "degradation_units": {"mechanical_lam_increment_mol": "mol"},
    }
    v_targets = np.linspace(4.1, 2.7, 50)
    encoded_qv = [[float(i) * 0.02, float((v - 2.5) / 1.7)] for i, v in enumerate(v_targets)]
    real_diag = {
        "status": "completed",
        "discharge_capacity_ah": 3.12,
        "charge_time_s": 28000.0,
        "degradation": {"mechanical_lam_increment_mol": 2e-9},
        "degradation_units": {"mechanical_lam_increment_mol": "mol"},
        "qv_summary": {"status": "completed", "model_encoded_qv": encoded_qv},
        "trajectory": [
            {
                "phase": "endpoint_0p1c_charge_cc_to_4p2v",
                "handoff": {"l_sei": 5e-9},
                "step_result": {"throughput_capacity_change_ah": [0.0, 2.75]},
            },
            {
                "phase": "endpoint_0p1c_charge_cv_to_0p175a",
                "step_result": {"throughput_capacity_change_ah": [0.0, 0.02]},
            },
            {
                "phase": "endpoint_0p1c_discharge_cc_to_2p5v",
                "step_result": {"throughput_capacity_change_ah": [0.0, 3.12]},
            },
        ],
    }

    obs = extract_mscc_external_observables(
        cycle_records=[real_cycle],
        end_0p1c_diagnostic=real_diag,
        start_capacity_ah=3.15,
    )
    assert obs["early_cv_fraction"] == pytest.approx(1.0)
    assert obs["cv_time_fraction"] == pytest.approx(0.4)
    assert obs["end_charge_capacity_ah"] == pytest.approx(2.77)
    assert obs["capacity_fade_ah"] == pytest.approx(0.03)
    assert obs["end_qv_mean_v"] == pytest.approx(float(np.mean(v_targets)))
    assert obs["end_qv_std_v"] == pytest.approx(float(np.std(v_targets)))

    poisoned_step_result = json.loads(json.dumps(real_cycle))
    poisoned_step_result["trajectory"][0]["step_result"]["negative_electrode_potential_v"] = -0.01
    with pytest.raises(ValueError, match="Oracle"):
        extract_mscc_external_observables(
            cycle_records=[poisoned_step_result],
            end_0p1c_diagnostic=real_diag,
            start_capacity_ah=3.15,
        )

    # Exercise _default_real_engine_builder wiring up to the solver call without running PyBaMM solve.
    from identification_7d.mscc_precheck import _default_real_engine_builder
    import mscc_simulation.endpoint_continuation as cont_mod

    class _DummyEngine:
        def __init__(self) -> None:
            self.prepared = False

        def prepare_from_rpt_endpoint(self) -> Any:
            self.prepared = True
            return type("Res", (), {"status": "completed"})()

    dummy_engine = _DummyEngine()
    captured: dict[str, Any] = {}

    def _fake_chain_runner(request, **kwargs):
        captured["request"] = request
        captured["kwargs"] = kwargs
        return {"status": "completed", "engine": dummy_engine}

    monkeypatch.setattr(cont_mod, "_default_chain_runner", _fake_chain_runner)
    sample = {
        "sample_index": 0,
        "sample_role": "anchor",
        "cell_id": 8,
        "start_rpt_cycle": 200,
        "theta_log10": [-18.0, -4.3, -7.0, -10.0, -17.5, -8.5, -24.2],
        "action": [1.25, 1.15, 0.90, 0.70],
    }
    engine = _default_real_engine_builder(
        sample,
        data_dir=_shared_data_dir(),
        results_dir=_shared_results_dir(),
        simulation_config_path=ROOT / "configs" / "mscc_simulation.json",
        eleven_d_prior_config_path=ROOT / "configs" / "sbi_0p1c_prior.json",
    )
    assert engine is dummy_engine
    assert dummy_engine.prepared is True
    assert captured["kwargs"]["engine_kwargs"]["seven_d_source"]["role"] == "feasibility_seed"

    import mscc_simulation.arbitrary_rpt_runner as adj_mod
    import mscc_simulation.endpoint_state as state_mod

    explicit_ckpt = tmp_path / "explicit_rpt200_checkpoint.json"
    explicit_ckpt.write_text("{}", encoding="utf-8")
    seen_ckpt_paths: list[Path] = []
    orig_load = state_mod.load_endpoint_checkpoint
    default_rpt200_ckpt = adj_mod.resolve_endpoint_checkpoint_path(
        results_dir=_shared_results_dir(),
        cell_id=8,
        start_rpt_cycle=200,
    )

    def _capturing_load(path: Any) -> Any:
        seen_ckpt_paths.append(Path(path))
        return orig_load(default_rpt200_ckpt)

    monkeypatch.setattr(state_mod, "load_endpoint_checkpoint", _capturing_load)
    sample_explicit = {**sample, "checkpoint_path": str(explicit_ckpt)}
    engine_explicit = _default_real_engine_builder(
        sample_explicit,
        data_dir=_shared_data_dir(),
        results_dir=_shared_results_dir(),
        simulation_config_path=ROOT / "configs" / "mscc_simulation.json",
        eleven_d_prior_config_path=ROOT / "configs" / "sbi_0p1c_prior.json",
    )
    assert engine_explicit is dummy_engine
    assert seen_ckpt_paths == [explicit_ckpt.resolve()]


def test_sharded_prepare_worker_aggregate_matches_sequential_and_cli_modes(tmp_path: Path, capsys: Any) -> None:
    import importlib.util
    from identification_7d.mscc_precheck import (
        aggregate_mscc_7d_precheck,
        prepare_mscc_7d_precheck_design,
        run_mscc_7d_precheck_sample,
    )

    sens = np.eye(7, dtype=np.float64) * 0.5
    design = generate_mscc_7d_precheck_design(n_samples=30, seed=11, cycles_per_run=4)
    mode_vec = np.array([s["mode"] for s in design["prior_specs"]], dtype=np.float64)
    scale_vec = np.array([s["prior_std"] for s in design["prior_specs"]], dtype=np.float64)

    def fake_engine_builder(sample: Mapping[str, Any]) -> _FakeEngine:
        theta_tilde = (np.asarray(sample["theta_log10"], dtype=np.float64) - mode_vec) / scale_vec
        idx = int(sample["sample_index"])
        return _FakeEngine(
            theta_tilde=theta_tilde,
            action=sample["action"],
            sensitivity=sens,
            fail_status="solver_failure" if idx == 29 else None,
            early_cv=(idx == 28),
        )

    seq_dir = tmp_path / "seq"
    seq_report = run_mscc_7d_precheck(
        n_samples=30,
        cycles_per_run=4,
        seed=11,
        output_dir=seq_dir,
        engine_builder=fake_engine_builder,
    )

    sharded_dir = tmp_path / "sharded"
    prepared = prepare_mscc_7d_precheck_design(
        n_samples=30,
        cycles_per_run=4,
        seed=11,
        output_dir=sharded_dir,
        discover_dev_cells=False,
    )
    assert (sharded_dir / "precheck_design.json").is_file()
    assert prepared["n_samples"] == 30

    with pytest.raises(FileExistsError):
        prepare_mscc_7d_precheck_design(n_samples=30, cycles_per_run=4, seed=11, output_dir=sharded_dir)

    for idx in range(29):
        rec = run_mscc_7d_precheck_sample(
            output_dir=sharded_dir,
            sample_index=idx,
            engine_builder=fake_engine_builder,
        )
        assert rec["sample_index"] == idx
        assert (sharded_dir / "samples" / f"sample_{idx:03d}.json").is_file()

    # Refusing overwrite on completed worker sample and failing aggregation when sample 29 is still missing.
    with pytest.raises(FileExistsError):
        run_mscc_7d_precheck_sample(output_dir=sharded_dir, sample_index=0, engine_builder=fake_engine_builder)
    with pytest.raises(FileNotFoundError, match="29"):
        aggregate_mscc_7d_precheck(output_dir=sharded_dir)

    run_mscc_7d_precheck_sample(
        output_dir=sharded_dir,
        sample_index=29,
        engine_builder=fake_engine_builder,
    )
    agg_report = aggregate_mscc_7d_precheck(output_dir=sharded_dir)
    assert agg_report == seq_report
    assert (sharded_dir / "precheck_summary.json").read_text(encoding="utf-8") == (
        seq_dir / "precheck_summary.json"
    ).read_text(encoding="utf-8")
    assert (sharded_dir / "precheck_samples.json").read_text(encoding="utf-8") == (
        seq_dir / "precheck_samples.json"
    ).read_text(encoding="utf-8")

    with pytest.raises(FileExistsError):
        aggregate_mscc_7d_precheck(output_dir=sharded_dir)

    # Exercise CLI flags for --prepare-design / --aggregate cleanly.
    script_path = ROOT / "scripts" / "joule_mj1_mscc_7d_precheck.py"
    spec = importlib.util.spec_from_file_location("cli_mscc_7d_precheck_modes", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    cli_dir = tmp_path / "cli_sharded"
    assert cli_mod.main(["--output-dir", str(cli_dir), "--n-samples", "30", "--cycles-per-run", "10", "--prepare-design"]) == 0
    prep_out = json.loads(capsys.readouterr().out)
    assert prep_out["status"] == "design_prepared"
    assert prep_out["n_samples"] == 30
    assert (cli_dir / "precheck_design.json").is_file()

    with pytest.raises(SystemExit):
        cli_mod.main(["--output-dir", str(cli_dir), "--prepare-design", "--aggregate"])


def test_two_anchor_recovery_design_has_fixed_budget_and_masked_diagnostic_score() -> None:
    design = generate_mscc_7d_recovery_design(
        anchor_cell_ids=(8, 33),
        seed=13,
        cycles_per_run=100,
    )
    assert design["study_kind"] == "two_anchor_40x100_recovery"
    assert design["n_samples"] == 40
    assert design["samples_per_anchor"] == 20
    assert design["cycles_per_run"] == 100
    assert design["deployable_update_eligible"] is False

    from collections import Counter

    counts = Counter((s["anchor_cell_id"], s["sample_role"]) for s in design["samples"])
    assert counts == Counter(
        {
            (8, "anchor"): 1,
            (8, "fd_plus"): 7,
            (8, "fd_minus"): 7,
            (8, "blind_prior_draw"): 5,
            (33, "anchor"): 1,
            (33, "fd_plus"): 7,
            (33, "fd_minus"): 7,
            (33, "blind_prior_draw"): 5,
        }
    )
    for cell_id in (8, 33):
        actions = {
            tuple(s["action"])
            for s in design["samples"]
            if s["anchor_cell_id"] == cell_id
        }
        assert len(actions) == 1

    records = []
    for sample in design["samples"]:
        theta = np.asarray(sample["theta_tilde"], dtype=float)
        y_obs = {name: float(theta[index % 7]) for index, name in enumerate(OBSERVABLE_NAMES)}
        mask = {name: True for name in OBSERVABLE_NAMES}
        if sample["anchor_cell_id"] == 8:
            mask["max_temperature_k"] = False
        records.append(
            {
                **sample,
                "status": "completed",
                "y_obs": y_obs,
                "observable_mask": mask,
            }
        )
    recovery = evaluate_mscc_7d_blind_recovery(
        records,
        prior_specs=design["prior_specs"],
    )
    assert recovery["blind_draw_count"] == 10
    assert recovery["blind_draws_within_prior"] == 10
    assert recovery["deployable_update_eligible"] is False
    by_cell = {c["anchor_cell_id"]: c for c in recovery["anchor_contexts"]}
    assert "max_temperature_k" not in by_cell[8]["observable_names"]
    assert "max_temperature_k" in by_cell[8]["unsupported_observables"]
    assert "max_temperature_k" in by_cell[33]["observable_names"]
    assert all(d["diagnostic_only"] for d in recovery["blind_draws"])


def test_recovery_partial_pairs_and_missing_shards_are_explicit(tmp_path: Path) -> None:
    from identification_7d.mscc_precheck import (
        aggregate_mscc_7d_precheck,
        prepare_mscc_7d_precheck_design,
    )

    design = generate_mscc_7d_recovery_design(anchor_cell_ids=(8, 33), seed=19, cycles_per_run=100)
    records = []
    for sample in design["samples"]:
        if sample["anchor_cell_id"] == 8 and sample["sample_role"] in {"fd_plus", "fd_minus"}:
            if sample["perturbed_param_index"] == 6:
                continue
        theta = np.asarray(sample["theta_tilde"], dtype=float)
        records.append(
            {
                **sample,
                "status": "completed",
                "y_obs": {name: float(theta[index % 7]) for index, name in enumerate(OBSERVABLE_NAMES)},
            }
        )
    recovery = evaluate_mscc_7d_blind_recovery(records, prior_specs=design["prior_specs"])
    context = next(c for c in recovery["anchor_contexts"] if c["anchor_cell_id"] == 8)
    assert context["status"] == "partial_fd_pairs"
    assert context["full_7d_complete"] is False
    assert 6 in context["unavailable_parameter_indices"]
    assert context["identifiability"]["parameter_indices"] == [0, 1, 2, 3, 4, 5]
    assert context["blind_draws"]
    assert context["blind_draws"][0]["recovered_theta_tilde"][6] is None
    assert context["blind_draws"][0]["deployable_update_eligible"] is False

    out_dir = tmp_path / "recovery_missing"
    prepare_mscc_7d_precheck_design(
        output_dir=out_dir,
        cycles_per_run=100,
        seed=19,
        discover_dev_cells=False,
        recovery_study=True,
        anchor_cell_ids=(8, 33),
    )
    samples_dir = out_dir / "samples"
    design_payload = json.loads((out_dir / "precheck_design.json").read_text(encoding="utf-8"))
    for idx, sample in enumerate(design_payload["samples"]):
        if idx == 7:
            continue
        record = {
            **sample,
            "status": "exception",
            "terminal_reason": "mock_failure",
            "failure_traceback": "traceback: mock failure",
            "y_obs": None,
        }
        (samples_dir / f"sample_{idx:03d}.json").write_text(
            json.dumps(record, ensure_ascii=False), encoding="utf-8"
        )
    report = aggregate_mscc_7d_precheck(output_dir=out_dir)
    assert report["aggregation_status"] == "partial"
    assert report["counts"]["total"] == 40
    assert report["counts"]["available"] == 39
    assert report["counts"]["missing"] == 1
    assert report["counts"]["missing_sample_indices"] == [7]
    assert len(report["sample_records"]) == 39
    assert all(int(record["sample_index"]) != 7 for record in report["sample_records"])

def test_conditional_predictor_reads_adjacent_protocol_and_only_cycle0(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    prior = load_li2025_7d_prior()
    current = {
        "cell_id": 12,
        "start_rpt_cycle": 300,
        "source_protocol_code": "M",
        "source_protocol_history": "DMDMH",
    }
    previous = {
        "cell_id": 12,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "source_protocol_code": "D",
    }
    assert predictor._previous_interval(current, [previous]) is previous
    assert previous["source_protocol_code"] == "D"
    assert current["source_protocol_history"][1] == "M"  # direct adjacency avoids this index trap

    measurement = tmp_path / "capacity_measurement_summary.json"
    measurement.write_text(
        '{"series":[{"cycle_number":0,"status":"completed","discharge_capacity_ah":3.101},'
        'THIS CYCLE-100 DATA MUST NOT BE PARSED',
        encoding="utf-8",
    )
    assert predictor._cycle0_capacity(measurement) == pytest.approx(3.101)

    nested = tmp_path / "nested_series.json"
    nested.write_text(
        '{"metadata":{"series":[{"cycle_number":0,"status":"completed",'
        '"discharge_capacity_ah":3.9}]}}',
        encoding="utf-8",
    )
    assert predictor._cycle0_capacity(nested) is None
    for index, cycle_number in enumerate((False, 0.5)):
        invalid_cycle = tmp_path / f"invalid_cycle_{index}.json"
        invalid_cycle.write_text(
            json.dumps({"series": [{"cycle_number": cycle_number, "status": "completed", "discharge_capacity_ah": 3.1}]}),
            encoding="utf-8",
        )
        assert predictor._cycle0_capacity(invalid_cycle) is None

    assert predictor._canonical_cell_split(1) == "development"
    assert predictor._canonical_cell_split(5) == "validation"
    assert predictor._canonical_cell_split(6) == "test"
    model = {
        "parameters": [2.0, 2.0, 0.0, 0.0, 0.0],
        "inventory_exponent": 1.0,
        "v_exponent": 1.0,
        "sei_feature_source": "planar_sei_mol",
    }
    context = {
        "planar_sei_mol": 7.0e-4,
        "source_protocol_code": "D",
        "start_rpt_cycle": 300,
        "eps_s_n": 0.58,
        "negative_sei_concentration_mol_m3": None,
    }
    theta, dq_sim, inverse = predictor._invert_response(model, context, 30.0, prior=prior)
    bounds = np.asarray([[item.lower, item.upper] for item in prior])
    assert np.all(np.asarray(theta) >= bounds[:, 0])
    assert np.all(np.asarray(theta) <= bounds[:, 1])
    assert theta[2:] == pytest.approx([item.mode for item in prior[2:]])
    # The full registered 2D SEI box is searched (no artificial one-dimensional ray).
    theta0_grid = np.linspace(prior[0].lower, prior[0].upper, predictor.INVERSE_GRID_POINTS)
    theta1_grid = np.linspace(prior[1].lower, prior[1].upper, predictor.INVERSE_GRID_POINTS)
    assert theta[0] == pytest.approx(float(theta0_grid[np.argmin(np.abs(theta0_grid - theta[0]))]), abs=1e-12)
    assert theta[1] == pytest.approx(float(theta1_grid[np.argmin(np.abs(theta1_grid - theta[1]))]), abs=1e-12)
    assert inverse["reachable_dq_sim_mah_min"] == pytest.approx(
        predictor._physical_response(
            [prior[0].lower, prior[1].upper, *[item.mode for item in prior[2:]]],
            context,
            model["parameters"],
            feature_source="planar_sei_mol",
        )
    )
    assert inverse["inverse_abs_error_mah"] <= predictor.INVERSE_LEVEL_TOLERANCE_MAH
    assert inverse["inverse_saturated"] is False
    assert dq_sim == pytest.approx(
        predictor._physical_response(theta, context, model["parameters"], feature_source="planar_sei_mol"),
        rel=1e-12,
    )


def test_conditional_predictor_rejects_noncanonical_pool_split(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    diagnostic_root = tmp_path / "diagnostic"
    pool_dir = diagnostic_root / "cell_5_rpt_200_n8_s44_seed0"
    pool_dir.mkdir(parents=True)
    interval = {
        "cell_id": 5,
        "cell_split": "validation",
        "split": "validation",
        "start_rpt_cycle": 200,
    }
    (pool_dir / "candidate_roster.json").write_text(
        json.dumps({"cell_split": "development", "interval": interval}),
        encoding="utf-8",
    )
    # This deliberately invalid JSON proves split rejection happens before the summary is opened.
    (pool_dir / "fit_replay_summary.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError, match="split label mismatch"):
        predictor._load_response_training(
            diagnostic_root,
            endpoint_root=tmp_path,
            reload_rows={},
            intervals=[],
        )


def test_conditional_predictor_export_is_development_only_and_deterministic(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    prior = load_li2025_7d_prior()
    endpoint_root = tmp_path / "endpoint_reload"
    diagnostic_root = tmp_path / "diagnostic"
    endpoint_root.mkdir()
    diagnostic_root.mkdir()
    intervals: list[dict[str, Any]] = []
    reload_rows: list[dict[str, Any]] = []

    def write_qv(path: Path, capacity_ah: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        qv = np.zeros((100, 2), dtype=np.float32)
        qv[:, 0] = np.linspace(0.0, capacity_ah / 3.5, 100, dtype=np.float32)
        qv[:, 1] = np.linspace(1.0, 0.0, 100, dtype=np.float32)
        np.save(path, qv)

    def add_interval(cell_id: int, split: str, start: int, end: int, protocol: str, *, forbid_end: bool = False) -> dict[str, Any]:
        q_start = 3.18 - 0.018 * cell_id - 0.002 * (start // 100)
        start_path = tmp_path / "observations" / f"cell_{cell_id}" / f"rpt_{start}.npy"
        write_qv(start_path, q_start)
        if forbid_end:
            end_path = tmp_path / "forbidden_validation_terminal.npy"
        else:
            end_path = tmp_path / "observations" / f"cell_{cell_id}" / f"rpt_{end}.npy"
            write_qv(end_path, q_start - 0.012 - 0.001 * (cell_id % 3))
        row = {
            "schema_version": 1,
            "slug": f"cell_{cell_id}_{start}_{end}",
            "cell_id": cell_id,
            "cell_split": split,
            "split": split,
            "start_rpt_cycle": start,
            "end_rpt_cycle": end,
            "source_protocol_code": protocol,
            "source_protocol_history": "DMDMH",
            "action": [0.5, 0.5, 0.5, 0.5],
            "start_observation_qv_path": str(start_path),
            "end_observation_qv_path": str(end_path),
        }
        intervals.append(row)
        if start == 200:
            reload_rows.append(
                {
                    "cell_id": cell_id,
                    "cell_split": split,
                    "rpt_cycle": start,
                    "status": "completed",
                    "accepted": True,
                    "reload_capacity_error_ah": 0.001 * (cell_id - 2),
                }
            )
            state_dir = endpoint_root / f"joule_mj1_cell_{cell_id}_rpt_{start}"
            state_dir.mkdir(parents=True)
            (state_dir / "inputs.json").write_text(
                json.dumps(
                    {
                        "cell_id": cell_id,
                        "start_rpt_cycle": start,
                        "draw_start_11d": {
                            "sampling_coordinates_11d": [
                                -14.5 - 0.05 * cell_id,
                                -15.2,
                                -4.2,
                                -4.0,
                                3.5,
                                1.8,
                                -3.2,
                                0.55 + 0.01 * cell_id,
                                0.55,
                                0.60,
                                0.18,
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (state_dir / f"rpt{start}_tail.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "rpt_status": "completed",
                        "anchor_discharge_capacity_ah": q_start,
                        "anchor_delta_capacity_ah": q_start + 0.001,
                        "corrected_handoff_delta": {
                            "planar_sei_mol": 1e-8 * cell_id,
                            "crack_sei_mol": 2e-9 * cell_id,
                            "dead_mol": 3e-9 * cell_id,
                        },
                    }
                ),
                encoding="utf-8",
            )
        return row

    for cell_id, protocol in ((1, "M"), (2, "D"), (3, "H")):
        add_interval(cell_id, "development", 100, 200, "M")
        interval = add_interval(cell_id, "development", 200, 300, protocol)
        pool_dir = diagnostic_root / f"cell_{cell_id}_rpt_200_n8_s44_seed{cell_id}_3"
        candidate_dir = pool_dir / "candidates"
        candidate_dir.mkdir(parents=True)
        candidates = []
        for index in range(3):
            theta = [item.mode for item in prior]
            theta[0] = min(prior[0].upper, prior[0].mode + 0.08 * (index + 1))
            theta[1] = max(prior[1].lower, prior[1].mode - 0.02 * index)
            theta[2] = min(prior[2].upper, prior[2].mode + 0.05 * index)
            result_dir = candidate_dir / f"candidate_{10000 + index}"
            result_dir.mkdir()
            q0 = 3.14 - 0.01 * cell_id + 0.0005 * index
            q100 = q0 - (0.02 + 0.003 * cell_id + 0.002 * index)
            candidates.append(
                {
                    "candidate_id": 10000 + index,
                    "theta_log10": theta,
                    "status": "completed",
                    "attempt_terminal": True,
                    "q0_ah": q0,
                    "q100_ah": q100,
                    "result_dir": str(result_dir),
                }
            )
            (result_dir / "capacity_measurement_summary.json").write_text(
                json.dumps(
                    {
                        "series": [
                            {"cycle_number": 0, "status": "completed", "discharge_capacity_ah": q0},
                            {"cycle_number": 100, "status": "completed", "discharge_capacity_ah": q100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
        (pool_dir / "candidate_roster.json").write_text(
            json.dumps({"cell_split": "development", "interval": interval}),
            encoding="utf-8",
        )
        (pool_dir / "fit_replay_summary.json").write_text(json.dumps({"rows": candidates}), encoding="utf-8")

    add_interval(5, "validation", 100, 200, "M")
    validation_interval = add_interval(5, "validation", 200, 300, "D", forbid_end=True)
    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps({"intervals": intervals}), encoding="utf-8")
    reload_path = tmp_path / "endpoint_reload_summary.json"
    reload_path.write_text(json.dumps({"rows": reload_rows}), encoding="utf-8")

    results = []
    for run in ("first", "second"):
        result = predictor.fit_and_export(
            roster_path=roster_path,
            endpoint_reload_summary_path=reload_path,
            endpoint_reload_root=endpoint_root,
            diagnostic_pools_root=diagnostic_root,
            model_output_dir=tmp_path / f"model_{run}",
            posterior_output_dir=tmp_path / f"posterior_{run}",
            target_split="validation",
        )
        results.append(result)
    posterior = results[0]["posteriors"][0]
    assert len(results[0]["posteriors"]) == 1
    assert posterior["terminal_observation_used"] is False
    assert posterior["fit_replay_only"] is False
    assert posterior["q0_source"] == "start_state_ridge_fallback"
    assert posterior["sei_inventory_source"] == "synthetic_fallback"
    assert posterior["planar_sei_mol"] == pytest.approx(0.0007 + 5e-8)
    assert posterior["negative_sei_concentration_mol_m3"] is None
    assert posterior["eps_s_n"] == pytest.approx(0.55 + 0.05)
    assert posterior["sei_feature_source"] == "planar_sei_mol"
    assert posterior["reachable_dq_sim_mah_min"] < posterior["reachable_dq_sim_mah_max"]
    assert isinstance(posterior["inverse_saturated"], bool)
    assert posterior["obs_feature_mode"] == "rpt_only"
    assert posterior["retention_cutoff_cycle"] == 200
    assert posterior["retention_future_cycles_excluded"] is True
    spec = results[0]["predictor_spec"]
    assert spec["model"] == "joule_mj1_mscc_7d_conditional_predictor_v5"
    assert spec["observed_feature_modes"] == ["rpt_only"]
    assert spec["development_training"]["p2d_response"]["loo_grouping"] == "cell_id"
    assert spec["development_training"]["p2d_response"]["inventory_exponent"] == 1.0
    assert spec["development_training"]["p2d_response"]["v_exponent"] == 1.0
    assert spec["frozen_models"][0]["excluded_cell_id"] is None
    assert posterior["cell_id"] == 5 and posterior["start_rpt_cycle"] == 200
    assert not Path(validation_interval["end_observation_qv_path"]).exists()
    bounds = np.asarray([[item.lower, item.upper] for item in prior])
    theta = np.asarray(posterior["theta_log10"])
    assert np.all(theta >= bounds[:, 0]) and np.all(theta <= bounds[:, 1])
    manifest = results[0]["training_particles_manifest"]
    assert manifest["training_particle_count"] == 9
    assert all(row["cell_id"] in {1, 2, 3} for row in manifest["training_particles"])
    assert all(row["q0_ah"] > row["q100_ah"] for row in manifest["training_particles"])
    for row in results[0]["posteriors"]:
        assert np.allclose(np.asarray(row["theta_log10"])[2:], [item.mode for item in prior[2:]])
        assert len(row["jacobian_7d"]) == len(row["active_bounds"]) == 7
        assert row["identifiable_rank"] in {0, 1}
        assert row["prior_dominated_coordinates"][-5:] == list(predictor.PARAMETER_ORDER[2:])
        assert row["parameter_truth_available"] is row["verdict_emitted"] is False
        context_audit = spec["context_by_target_interval"]["5:200"]
        assert all(row[name] == value for name, value in context_audit.items())

    for filename in ("predictor_spec.json", "training_particles_manifest.json"):
        assert (tmp_path / "model_first" / filename).read_bytes() == (tmp_path / "model_second" / filename).read_bytes()
    first_post = next((tmp_path / "posterior_first").glob("*.json"))
    second_post = tmp_path / "posterior_second" / first_post.name
    assert first_post.read_bytes() == second_post.read_bytes()



def _build_predictor_fixture(tmp_path: Path, *, include_test_cell: bool = False) -> dict[str, Any]:
    """Synthetic development pools plus accepted validation/test start states."""
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    prior = load_li2025_7d_prior()
    endpoint_root = tmp_path / "endpoint_reload"
    diagnostic_root = tmp_path / "diagnostic"
    endpoint_root.mkdir()
    diagnostic_root.mkdir()
    intervals: list[dict[str, Any]] = []
    reload_rows: list[dict[str, Any]] = []

    def write_qv(path: Path, capacity_ah: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        qv = np.zeros((100, 2), dtype=np.float32)
        qv[:, 0] = np.linspace(0.0, capacity_ah / 3.5, 100, dtype=np.float32)
        qv[:, 1] = np.linspace(1.0, 0.0, 100, dtype=np.float32)
        np.save(path, qv)

    def add_interval(
        cell_id: int,
        split: str,
        start: int,
        end: int,
        protocol: str,
        *,
        forbid_end: bool,
    ) -> dict[str, Any]:
        q_start = 3.18 - 0.018 * cell_id - 0.002 * (start // 100)
        start_path = tmp_path / "observations" / f"cell_{cell_id}" / f"rpt_{start}.npy"
        write_qv(start_path, q_start)
        if forbid_end:
            end_path = tmp_path / "forbidden_terminal" / f"cell_{cell_id}_rpt_{end}.npy"
        else:
            end_path = tmp_path / "observations" / f"cell_{cell_id}" / f"rpt_{end}.npy"
            write_qv(end_path, q_start - 0.012 - 0.001 * (cell_id % 3))
        row = {
            "schema_version": 1,
            "slug": f"cell_{cell_id}_{start}_{end}",
            "cell_id": cell_id,
            "cell_split": split,
            "split": split,
            "start_rpt_cycle": start,
            "end_rpt_cycle": end,
            "source_protocol_code": protocol,
            "source_protocol_history": "DMDMH",
            "action": [0.5, 0.5, 0.5, 0.5],
            "start_observation_qv_path": str(start_path),
            "end_observation_qv_path": str(end_path),
        }
        intervals.append(row)
        if start == 200:
            reload_rows.append(
                {
                    "cell_id": cell_id,
                    "cell_split": split,
                    "rpt_cycle": start,
                    "status": "completed",
                    "accepted": True,
                    "reload_capacity_error_ah": 0.001 * (cell_id - 2),
                }
            )
            state_dir = endpoint_root / f"joule_mj1_cell_{cell_id}_rpt_{start}"
            state_dir.mkdir(parents=True)
            (state_dir / "inputs.json").write_text(
                json.dumps(
                    {
                        "cell_id": cell_id,
                        "start_rpt_cycle": start,
                        "draw_start_11d": {
                            "sampling_coordinates_11d": [
                                -14.5 - 0.05 * cell_id,
                                -15.2,
                                -4.2,
                                -4.0,
                                3.5,
                                1.8,
                                -3.2,
                                0.55 + 0.01 * cell_id,
                                0.55,
                                0.60,
                                0.18,
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (state_dir / f"rpt{start}_tail.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "rpt_status": "completed",
                        "anchor_discharge_capacity_ah": q_start,
                        "anchor_delta_capacity_ah": q_start + 0.001,
                        "corrected_handoff_delta": {
                            "planar_sei_mol": 1e-8 * cell_id,
                            "crack_sei_mol": 2e-9 * cell_id,
                            "dead_mol": 3e-9 * cell_id,
                        },
                    }
                ),
                encoding="utf-8",
            )
        return row

    for cell_id, protocol in ((1, "M"), (2, "D"), (3, "H")):
        add_interval(cell_id, "development", 100, 200, "M", forbid_end=False)
        interval = add_interval(cell_id, "development", 200, 300, protocol, forbid_end=False)
        pool_dir = diagnostic_root / f"cell_{cell_id}_rpt_200_n8_s44_seed{cell_id}_3"
        candidate_dir = pool_dir / "candidates"
        candidate_dir.mkdir(parents=True)
        candidates = []
        for index in range(3):
            theta = [item.mode for item in prior]
            theta[0] = min(prior[0].upper, prior[0].mode + 0.08 * (index + 1))
            theta[1] = max(prior[1].lower, prior[1].mode - 0.02 * index)
            theta[2] = min(prior[2].upper, prior[2].mode + 0.05 * index)
            result_dir = candidate_dir / f"candidate_{10000 + index}"
            result_dir.mkdir()
            q0 = 3.14 - 0.01 * cell_id + 0.0005 * index
            q100 = q0 - (0.02 + 0.003 * cell_id + 0.002 * index)
            candidates.append(
                {
                    "candidate_id": 10000 + index,
                    "theta_log10": theta,
                    "status": "completed",
                    "attempt_terminal": True,
                    "q0_ah": q0,
                    "q100_ah": q100,
                    "result_dir": str(result_dir),
                }
            )
            (result_dir / "capacity_measurement_summary.json").write_text(
                json.dumps(
                    {
                        "series": [
                            {"cycle_number": 0, "status": "completed", "discharge_capacity_ah": q0},
                            {"cycle_number": 100, "status": "completed", "discharge_capacity_ah": q100},
                        ]
                    }
                ),
                encoding="utf-8",
            )
        (pool_dir / "candidate_roster.json").write_text(
            json.dumps({"cell_split": "development", "interval": interval}),
            encoding="utf-8",
        )
        (pool_dir / "fit_replay_summary.json").write_text(json.dumps({"rows": candidates}), encoding="utf-8")

    add_interval(5, "validation", 100, 200, "M", forbid_end=False)
    validation_interval = add_interval(5, "validation", 200, 300, "D", forbid_end=True)
    test_interval = None
    if include_test_cell:
        add_interval(6, "test", 100, 200, "M", forbid_end=False)
        test_interval = add_interval(6, "test", 200, 300, "D", forbid_end=True)

    roster_path = tmp_path / "roster.json"
    roster_path.write_text(json.dumps({"intervals": intervals}), encoding="utf-8")
    reload_path = tmp_path / "endpoint_reload_summary.json"
    reload_path.write_text(json.dumps({"rows": reload_rows}), encoding="utf-8")
    return {
        "roster_path": roster_path,
        "reload_path": reload_path,
        "endpoint_root": endpoint_root,
        "diagnostic_root": diagnostic_root,
        "validation_interval": validation_interval,
        "test_interval": test_interval,
        "intervals": intervals,
    }


def test_predictor_native_pde_response_scaling_and_feature_sources() -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    parameters = [1.7, 0.1, 0.05, -0.02, -0.06]
    base_context = {
        "planar_sei_mol": 7.0e-4,
        "negative_sei_concentration_mol_m3": 50.0,
        "eps_s_n": 0.64,
        "source_protocol_code": "M",
        "start_rpt_cycle": 300,
    }
    theta = [-18.0, -4.28, -7.0, -10.0, -17.5, -8.5, -24.2]
    v = theta[1] + 4.2

    # Exact PyBaMM PDE scale: L0 = ratio * 0.64/eps * 10^V and prefactor eps/0.64.
    ratio, l0, prefactor = predictor._sei_inventory_ratio(
        {**base_context, "eps_s_n": 0.5}, feature_source="c_sei"
    ), *predictor._sei_thickness_terms(
        {**base_context, "eps_s_n": 0.5},
        v,
        feature_source="c_sei",
        inventory_exponent=1.0,
        v_exponent=1.0,
    )
    assert ratio == pytest.approx(50.0 / predictor.SEI_CONCENTRATION_REFERENCE_MOL_M3)
    assert l0 == pytest.approx(ratio * (0.64 / 0.5) * 10.0**v)
    assert prefactor == pytest.approx(0.5 / 0.64)

    growth = 10.0**parameters[1] * 10.0 ** (
        parameters[2] * 0.0 + parameters[3] * 0.0 + parameters[4] * 0.0
    ) * 10.0 ** (theta[0] + 17.0)
    expected = prefactor * 10.0**parameters[0] * 10.0 ** (-v) * (np.sqrt(l0 * l0 + growth) - l0)
    response = predictor._physical_response(
        theta,
        {**base_context, "eps_s_n": 0.5},
        parameters,
        feature_source="c_sei",
    )
    assert response == pytest.approx(float(expected), rel=1e-13)

    # Doubling the native concentration doubles L0 and lowers the parabolic increment.
    thicker = predictor._physical_response(theta, base_context, parameters, feature_source="c_sei")
    higher_ratio = predictor._physical_response(
        theta,
        {**base_context, "negative_sei_concentration_mol_m3": 100.0},
        parameters,
        feature_source="c_sei",
    )
    assert higher_ratio < thicker
    # Larger active fraction lowers L0 and raises the area factor.
    larger_eps = predictor._physical_response(
        theta,
        {**base_context, "eps_s_n": 0.7},
        parameters,
        feature_source="c_sei",
    )
    assert larger_eps > thicker
    # The synthetic fallback reproduces the planar-inventory ratio exactly.
    fallback = predictor._physical_response(
        theta,
        {**base_context, "negative_sei_concentration_mol_m3": None},
        parameters,
        feature_source="c_sei",
    )
    planar = predictor._physical_response(theta, base_context, parameters, feature_source="planar_sei_mol")
    assert fallback == pytest.approx(planar, rel=1e-13)


def test_predictor_inverse_searches_registered_box_and_flags_saturation() -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    prior = load_li2025_7d_prior()
    bounds = np.asarray([[item.lower, item.upper] for item in prior])
    context = {
        "planar_sei_mol": 7.0e-4,
        "negative_sei_concentration_mol_m3": None,
        "eps_s_n": 0.58,
        "source_protocol_code": "D",
        "start_rpt_cycle": 300,
    }
    # Tiny growth: the full box only reaches a few mAh.
    tiny_model = {
        "parameters": [2.0, -6.0, 0.0, 0.0, 0.0],
        "inventory_exponent": 1.0,
        "v_exponent": 1.0,
        "sei_feature_source": "planar_sei_mol",
    }
    theta, dq_sim, inverse = predictor._invert_response(tiny_model, context, 500.0, prior=prior)
    assert inverse["inverse_saturated"] is True
    assert inverse["reachable_dq_sim_mah_max"] < 500.0
    # The reachable maximum is the registered upper corner (theta0_upper, theta1_lower).
    corner = [prior[0].upper, prior[1].lower, *[item.mode for item in prior[2:]]]
    assert inverse["reachable_dq_sim_mah_max"] == pytest.approx(
        predictor._physical_response(corner, context, tiny_model["parameters"], feature_source="planar_sei_mol"),
        rel=1e-12,
    )
    assert inverse["reachable_dq_sim_mah_min"] == pytest.approx(
        predictor._physical_response(
            [prior[0].lower, prior[1].upper, *[item.mode for item in prior[2:]]],
            context,
            tiny_model["parameters"],
            feature_source="planar_sei_mol",
        ),
        rel=1e-12,
    )
    assert np.all(np.asarray(theta) >= bounds[:, 0]) and np.all(np.asarray(theta) <= bounds[:, 1])
    assert theta[2:] == pytest.approx([item.mode for item in prior[2:]])
    # Inside the min-error + tolerance level set the prior-mode-nearest point wins.
    theta0_grid = np.linspace(prior[0].lower, prior[0].upper, predictor.INVERSE_GRID_POINTS)
    theta1_grid = np.linspace(prior[1].lower, prior[1].upper, predictor.INVERSE_GRID_POINTS)
    grid0, grid1 = np.meshgrid(theta0_grid, theta1_grid, indexing="ij")
    responses = predictor._response_grid(grid0, grid1, context, tiny_model)
    level = responses >= responses.max() - predictor.INVERSE_LEVEL_TOLERANCE_MAH
    assert level[int(np.argmin(np.abs(theta0_grid - theta[0]))), int(np.argmin(np.abs(theta1_grid - theta[1])))]
    std0 = predictor._triangular_std(prior[0])
    std1 = predictor._triangular_std(prior[1])
    distance = ((grid0 - prior[0].mode) / std0) ** 2 + ((grid1 - prior[1].mode) / std1) ** 2
    assert distance[int(np.argmin(np.abs(theta0_grid - theta[0]))), int(np.argmin(np.abs(theta1_grid - theta[1])))] == pytest.approx(
        float(np.min(distance[level])), rel=1e-12
    )

    # A reachable target is not saturated and stays on a registered grid point.
    reachable_target = float(inverse["reachable_dq_sim_mah_min"] + inverse["reachable_dq_sim_mah_max"]) / 2.0
    theta_mid, dq_mid, mid_inverse = predictor._invert_response(tiny_model, context, reachable_target, prior=prior)
    assert mid_inverse["inverse_saturated"] is False
    assert mid_inverse["inverse_abs_error_mah"] <= predictor.INVERSE_LEVEL_TOLERANCE_MAH
    assert theta_mid[0] == pytest.approx(float(theta0_grid[np.argmin(np.abs(theta0_grid - theta_mid[0]))]), abs=1e-12)
    assert theta_mid[1] == pytest.approx(float(theta1_grid[np.argmin(np.abs(theta1_grid - theta_mid[1]))]), abs=1e-12)
    # Deterministic repeat.
    theta_again, dq_again, _ = predictor._invert_response(tiny_model, context, reachable_target, prior=prior)
    assert theta_again == theta_mid
    assert dq_again == dq_mid


def test_predictor_v5_inverse_refines_all_seven_coordinates() -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    prior = load_li2025_7d_prior()
    mode = np.asarray([item.mode for item in prior])
    model = {
        "response_kind": predictor.LEDGER_RESPONSE,
        "ec_partial_molar_volume_m3_mol": 6.667e-5,
        "ledger_parameters": {
            "planar_sei": [1.0, 0.1, 0.0],
            "crack_sei": [1.2, 0.1, 0.0],
            "crack_area_gain": 0.5,
            "plating_net": [1.0, 0.2, 0.5, 0.01],
            "lam_n_exposure": 2.0,
            "lam_p_exposure": 2.0,
            "dryout_exposure": 0.8,
        },
        "readout_parameters": [1.0, 1.0, 1.0],
    }
    context = {
        "planar_sei_mol": 0.0007,
        "crack_sei_mol": 0.0011,
        "eps_s_n": 0.64,
        "accessible_fraction": 0.98,
        "pore_volume_m3": 4e-6,
        "reservoir_volume_m3": 0.0,
        "q_start_ah": 3.1,
        "start_rpt_cycle": 300,
    }

    def predict(theta):
        return predictor._predict_response(model, theta, context)

    center, _, interior = predictor._invert_response(model, context, predict(mode), prior=prior)
    assert center == mode.tolist()
    assert interior["active_bounds"] == ["interior"] * 7
    assert interior["identifiable_rank"] == 1
    step = np.eye(7) * 1e-5
    numerical = np.array([(predict(mode + h) - predict(mode - h)) / 2e-5 for h in step])
    assert np.all(numerical != 0)
    assert interior["jacobian_7d"] == pytest.approx(numerical, rel=1e-5, abs=1e-9)
    assert interior["jacobian_singular_values"] == pytest.approx([np.linalg.norm(interior["jacobian_scaled_7d"])])

    corner = [item.lower if index == 1 else item.upper for index, item in enumerate(prior)]
    max_drop = predict(corner)
    target = max_drop + 10.0
    result = predictor._invert_response(model, context, target, prior=prior)
    theta, drop, diagnostics = result
    assert set(diagnostics["active_bounds"]) - {"interior"}
    assert diagnostics["inverse_saturated"] is True
    assert diagnostics["reachable_dq_sim_mah_max"] == pytest.approx(max_drop)
    assert drop == pytest.approx(predict(theta))
    assert 10.0 <= diagnostics["inverse_abs_error_mah"] <= 10.05
    assert any(theta[i] != mode[i] for i in range(2, 7))
    assert result == predictor._invert_response(model, context, target, prior=prior)


def test_predictor_v5_extra_pools_load_signed_mechanism_ledger(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    fixture = _build_predictor_fixture(tmp_path)
    main_pool = next(fixture["diagnostic_root"].glob("cell_1_*"))
    pool = tmp_path / "orthogonal" / "cell_1_rpt_200_300"
    candidate = pool / "candidates" / "candidate_9"
    candidate.mkdir(parents=True)
    (pool / "candidate_roster.json").write_bytes((main_pool / "candidate_roster.json").read_bytes())
    particles = json.loads((main_pool / "fit_replay_summary.json").read_text())["rows"]
    (pool / "fit_replay_summary.json").write_text(json.dumps({"rows": [{**particles[0], "candidate_id": 9}]}))
    charge = dict.fromkeys(predictor.REACTION_LOSS_NAMES, 2e-6)
    discharge = dict.fromkeys(predictor.REACTION_LOSS_NAMES, 1e-6)
    discharge["plating_lithium_loss_mol"] = -1.5e-6
    (candidate / "preparation.json").write_text(json.dumps({
        "trajectory": [{"handoff": {"target_fraction": 0.98}}],
        "degradation": {"preparation": charge},
    }))
    (candidate / "continuation_summary.json").write_text(json.dumps({
        "status": "completed",
        "cycles": [{"status": "completed", "degradation": {"mscc_charge": charge, "return_discharge": discharge}}],
        "final_engine_state": {"boundary_accessible_fraction": 0.97},
    }))
    blocked_pool = pool.parent / "holdout"
    blocked_pool.mkdir()
    (blocked_pool / "candidate_roster.json").write_text(json.dumps({
        "cell_split": "validation", "interval": fixture["validation_interval"],
    }))
    (blocked_pool / "fit_replay_summary.json").write_text("this file must not be opened")
    intervals, reload = predictor._load_inputs(fixture["roster_path"], fixture["reload_path"])
    rows, metadata = predictor._load_response_training(
        fixture["diagnostic_root"], endpoint_root=fixture["endpoint_root"], reload_rows=reload,
        intervals=intervals, extra_diagnostic_pools_roots=(pool.parent, pool),
    )
    assert len(rows) == 10
    assert metadata["development_pool_count"] == 4
    ledger, = [row["mechanism_ledger"] for row in rows if row["mechanism_ledger"] is not None]
    assert ledger["plating_lithium_loss_mol"] == pytest.approx(0.5e-6)
    assert ledger["positive_lam_lithium_loss_mol"] == pytest.approx(3e-6)
    assert ledger["preparation"] == charge
    assert ledger["accessible_fraction_start"] == pytest.approx(0.98)
    assert ledger["accessible_fraction_end"] == pytest.approx(0.97)


def test_retention_strict_cutoff_features_and_model_selection() -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    history = {
        cell: {cycle: 3.4 - 1.0e-5 * cell * cycle for cycle in range(1, 301)}
        for cell in range(1, 7)
    }
    # A leaked future value that must never influence a start-RPT-200 window.
    history[1][250] = 999.0
    rows = []
    for cell in range(1, 7):
        for start in (200, 300):
            features = predictor._retention_features(history, cell_id=cell, cutoff_cycle=start)
            assert features["retention_window_max_cycle"] <= start
            rows.append(
                {
                    "cell_id": cell,
                    "start_rpt_cycle": start,
                    "source_protocol_code": "M",
                    "previous_protocol_code": "D",
                    "q_start_ah": 3.1,
                    "delta_q_prev_mah": 4.0,
                    "delta_q_obs_mah": 8.0 + 2.0 * features["retention_decay_50_mah"],
                    **features,
                }
            )
    assert predictor._retention_features(history, cell_id=1, cutoff_cycle=200)["retention_decay_50_mah"] < 100.0
    assert predictor._retention_features(history, cell_id=1, cutoff_cycle=300)["retention_decay_50_mah"] > 100.0
    window = predictor._retention_window({199: 3.0, 200: 2.9, 201: -999.0}, cutoff_cycle=200)
    assert window == {199: 3.0, 200: 2.9}
    with pytest.raises(ValueError):
        predictor._retention_features(history, cell_id=1, cutoff_cycle=-1)

    model, info = predictor._select_retention_obs_model(rows, shrinkage_weight=None)
    assert model is not None
    assert info["retention_model_selected"] is True
    assert info["nested_shrinkage_weight_selection"] is True
    assert info["feature_mode"] == predictor.RETENTION_FEATURE_MODE
    assert info["retention_future_cycles_excluded"] is True
    assert info["retention_cutoff_rule"] == "cycle <= start_rpt_cycle"
    assert info["selected_alpha"] in predictor.RIDGE_ALPHAS
    assert info["evaluation_interval_count"] == len(rows)
    assert info["training_interval_count"] == sum(float(r["delta_q_obs_mah"]) < 66.0 for r in rows)
    assert info["non_rollover_lt66_loo_cv_mae_mah"] is not None
    assert info["rollover_ge66_loo_cv_mae_mah"] is not None
    # Verify outer LOO baseline denominator matches _select_obs_model when shrinkage weight is fixed.
    _, fixed_info = predictor._select_retention_obs_model(rows, shrinkage_weight=0.15)
    base_model, base_info = predictor._select_obs_model(rows)
    if base_model["shrinkage_weight"] == 0.15:
        assert fixed_info["baseline_loo_cv_mae_mah"] == pytest.approx(
            base_info["loo_cv_mae_mah"], rel=1e-12, abs=1e-12
        )
    errors = [
        abs(predictor._predict_obs(model, row) - float(row["delta_q_obs_mah"]))
        for row in rows
        if float(row["delta_q_obs_mah"]) < 66.0
    ]
    assert float(np.mean(errors)) < info["baseline_non_rollover_lt66_loo_cv_mae_mah"]
    # Round-trip through the frozen serialization used by export-frozen.
    restored = predictor._deserialize_obs_model(predictor._serialize_obs_model(model))
    assert predictor._predict_obs(restored, rows[0]) == pytest.approx(predictor._predict_obs(model, rows[0]), rel=0, abs=0)


def _write_retention_csv(path: Path, *, poison_future: bool) -> None:
    header = ["", *[str(cell) for cell in range(1, 82)]]
    lines = [",".join(header), ",".join(["CYC", *["DMMMM"] * 81])]
    for cycle in range(1, 301):
        values = []
        for cell in range(1, 82):
            capacity = 3.40 - 0.0012 * cell - 0.0004 * cycle
            if poison_future and cycle > 200:
                capacity = 999.0 if cycle % 2 else -999.0
            values.append(f"{capacity:.6f}")
        lines.append(",".join([str(cycle), *values]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_retention_csv_strict_cutoff_is_poison_proof(tmp_path: Path) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor

    fixture = _build_predictor_fixture(tmp_path)
    clean_csv = tmp_path / "Retention_clean.csv"
    poisoned_csv = tmp_path / "Retention_poisoned.csv"
    _write_retention_csv(clean_csv, poison_future=False)
    _write_retention_csv(poisoned_csv, poison_future=True)

    clean_history = predictor._load_retention_history(poisoned_csv)
    assert clean_history[1][250] < 0.0
    clean_features = predictor._retention_features(clean_history, cell_id=1, cutoff_cycle=200)
    assert max(clean_history[1]) == 300
    assert clean_features["retention_window_max_cycle"] == 200
    lines = poisoned_csv.read_text().splitlines()
    for index in range(202, len(lines)):
        cycle, *values = lines[index].split(",")
        lines[index] = ",".join([cycle, *["forbidden_future"] * len(values)])
    poisoned_csv.write_text("\n".join(lines) + "\n")

    outputs = []
    for run in ("clean", "poisoned"):
        csv_path = clean_csv if run == "clean" else poisoned_csv
        result = predictor.fit_and_export(
            roster_path=fixture["roster_path"],
            endpoint_reload_summary_path=fixture["reload_path"],
            endpoint_reload_root=fixture["endpoint_root"],
            diagnostic_pools_root=fixture["diagnostic_root"],
            model_output_dir=tmp_path / f"model_{run}",
            posterior_output_dir=tmp_path / f"posterior_{run}",
            target_split="validation",
            retention_csv=csv_path,
        )
        outputs.append(result)
    # Both runs are numerically identical: no cycle after start_rpt_cycle was read.
    clean_spec = json.loads((tmp_path / "model_clean" / "predictor_spec.json").read_text(encoding="utf-8"))
    poisoned_spec = json.loads((tmp_path / "model_poisoned" / "predictor_spec.json").read_text(encoding="utf-8"))
    clean_spec.pop("retention_csv")
    poisoned_spec.pop("retention_csv")
    assert clean_spec == poisoned_spec
    assert (tmp_path / "model_clean" / "training_particles_manifest.json").read_bytes() == (
        tmp_path / "model_poisoned" / "training_particles_manifest.json"
    ).read_bytes()
    posterior_clean = next((tmp_path / "posterior_clean").glob("*.json"))
    posterior_poisoned = tmp_path / "posterior_poisoned" / posterior_clean.name
    assert posterior_clean.read_bytes() == posterior_poisoned.read_bytes()

    spec = outputs[0]["predictor_spec"]
    assert spec["retention_cutoff_rule"] == "cycle <= start_rpt_cycle"
    assert spec["retention_future_cycles_excluded"] is True
    assert spec["observed_feature_modes"] in (["rpt_only"], [predictor.RETENTION_FEATURE_MODE])
    posterior = outputs[0]["posteriors"][0]
    assert posterior["retention_cutoff_cycle"] == 200
    assert posterior["retention_future_cycles_excluded"] is True
    assert posterior["obs_feature_mode"] in ("rpt_only", predictor.RETENTION_FEATURE_MODE)
    assert outputs[0]["predictor_spec"]["development_training"]["observed_delta_q"].get("retention_comparison")


def test_export_frozen_matches_fit_and_export_and_passes_acceptance_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts import joule_mj1_mscc_7d_conditional_predictor as predictor
    from scripts.joule_mj1_mscc_capacity_acceptance import _load_interval_seven_d_posterior

    fixture = _build_predictor_fixture(tmp_path, include_test_cell=True)
    fitted = predictor.fit_and_export(
        roster_path=fixture["roster_path"],
        endpoint_reload_summary_path=fixture["reload_path"],
        endpoint_reload_root=fixture["endpoint_root"],
        diagnostic_pools_root=fixture["diagnostic_root"],
        model_output_dir=tmp_path / "model_fit",
        posterior_output_dir=tmp_path / "posterior_fit",
        target_split="validation",
    )
    spec_path = tmp_path / "model_fit" / "predictor_spec.json"
    assert fitted["predictor_spec"]["model"] == "joule_mj1_mscc_7d_conditional_predictor_v5"

    def forbidden_fit(*args, **kwargs):
        pytest.fail("frozen export re-fit the response")

    monkeypatch.setattr(predictor, "_fit_ledger_response", forbidden_fit)
    frozen_validation = predictor.export_frozen(
        model_spec_path=spec_path,
        roster_path=fixture["roster_path"],
        endpoint_reload_summary_path=fixture["reload_path"],
        endpoint_reload_root=fixture["endpoint_root"],
        target_split="validation",
        posterior_output_dir=tmp_path / "posterior_frozen_validation",
    )
    fit_posterior = next((tmp_path / "posterior_fit").glob("*.json"))
    frozen_posterior = tmp_path / "posterior_frozen_validation" / fit_posterior.name
    assert fit_posterior.read_bytes() == frozen_posterior.read_bytes()
    assert frozen_validation["posteriors"][0]["terminal_observation_used"] is False

    roster_entry = {
        "cell_id": 5,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "action": [0.5, 0.5, 0.5, 0.5],
    }
    values, metadata = _load_interval_seven_d_posterior(frozen_posterior, roster_entry=roster_entry)
    assert len(values) == 7
    assert metadata["inference_kind"] == "holdout_prediction"
    assert metadata["seven_d_role"] == "holdout_frozen_prediction_draw"
    assert metadata["terminal_observation_used"] is False
    assert metadata["fit_replay_only"] is False
    assert metadata["draw_index"] == 0

    legacy = json.loads(spec_path.read_text(encoding="utf-8"))
    legacy["model"] = "joule_mj1_mscc_7d_conditional_predictor_v4"
    legacy["frozen_models"][0]["response_model"] = {
        "parameters": [2.0, 1.0, 0.0, 0.0, 0.0],
        "inventory_exponent": 1.0,
        "v_exponent": 1.0,
        "sei_feature_source": "planar_sei_mol",
    }
    legacy_path = tmp_path / "legacy_spec.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    legacy_posterior, = predictor.export_frozen(
        model_spec_path=legacy_path,
        roster_path=fixture["roster_path"],
        endpoint_reload_summary_path=fixture["reload_path"],
        endpoint_reload_root=fixture["endpoint_root"],
        target_split="validation",
        posterior_output_dir=tmp_path / "posterior_v4",
    )["posteriors"]
    assert legacy_posterior["theta_log10"][2:] == [item.mode for item in load_li2025_7d_prior()[2:]]
    assert legacy_posterior["jacobian_7d"][2:] == [0.0] * 5

    # Whole-cell test export is pure inference from the same frozen spec.
    test_export = predictor.export_frozen(
        model_spec_path=spec_path,
        roster_path=fixture["roster_path"],
        endpoint_reload_summary_path=fixture["reload_path"],
        endpoint_reload_root=fixture["endpoint_root"],
        target_split="test",
        posterior_output_dir=tmp_path / "posterior_frozen_test",
    )
    assert len(test_export["posteriors"]) == 1
    test_posterior = test_export["posteriors"][0]
    assert test_posterior["cell_split"] == "test"
    assert test_posterior["terminal_observation_used"] is False
    assert test_posterior["fit_replay_only"] is False
    test_path = next((tmp_path / "posterior_frozen_test").glob("*.json"))
    test_entry = {
        "cell_id": 6,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "action": [0.5, 0.5, 0.5, 0.5],
    }
    test_values, test_metadata = _load_interval_seven_d_posterior(test_path, roster_entry=test_entry)
    assert len(test_values) == 7
    assert test_metadata["inference_kind"] == "holdout_prediction"
    assert not Path(fixture["test_interval"]["end_observation_qv_path"]).exists()
    assert not Path(fixture["validation_interval"]["end_observation_qv_path"]).exists()

    # Leaky or missing frozen specs are rejected before any export.
    leaked = json.loads(spec_path.read_text(encoding="utf-8"))
    leaked["terminal_observation_used"] = True
    leaked_path = tmp_path / "leaked_spec.json"
    leaked_path.write_text(json.dumps(leaked), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        predictor.export_frozen(
            model_spec_path=leaked_path,
            roster_path=fixture["roster_path"],
            endpoint_reload_summary_path=fixture["reload_path"],
            endpoint_reload_root=fixture["endpoint_root"],
            target_split="test",
            posterior_output_dir=tmp_path / "posterior_leaked",
        )
    with pytest.raises(FileNotFoundError):
        predictor.export_frozen(
            model_spec_path=tmp_path / "missing_spec.json",
            roster_path=fixture["roster_path"],
            endpoint_reload_summary_path=fixture["reload_path"],
            endpoint_reload_root=fixture["endpoint_root"],
            target_split="test",
            posterior_output_dir=tmp_path / "posterior_missing",
        )
    assert not (tmp_path / "posterior_leaked").exists()
    assert not (tmp_path / "posterior_missing").exists()

    # Mutating source_protocol_code on a same-split frozen export must be rejected.
    mutated_roster = json.loads(fixture["roster_path"].read_text(encoding="utf-8"))
    for row in mutated_roster["intervals"]:
        if int(row["cell_id"]) == 5 and int(row["start_rpt_cycle"]) == 200:
            row["source_protocol_code"] = "H"
    mutated_roster_path = tmp_path / "mutated_roster.json"
    mutated_roster_path.write_text(json.dumps(mutated_roster), encoding="utf-8")
    with pytest.raises(ValueError, match="roster input mismatch"):
        predictor.export_frozen(
            model_spec_path=spec_path,
            roster_path=mutated_roster_path,
            endpoint_reload_summary_path=fixture["reload_path"],
            endpoint_reload_root=fixture["endpoint_root"],
            target_split="validation",
            posterior_output_dir=tmp_path / "posterior_mutated_proto",
        )
    assert not (tmp_path / "posterior_mutated_proto").exists()

    # Mismatched candidate inputs.json theta_log10 must be rejected by _load_response_training.
    cand_dir = tmp_path / "mismatched_cand"
    cand_dir.mkdir()
    (cand_dir / "inputs.json").write_text(
        json.dumps(
            {
                "cell_id": 1,
                "start_rpt_cycle": 200,
                "target_interval_seven_d_log10": [item.lower for item in load_li2025_7d_prior()],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match summary theta_log10"):
        predictor._validate_candidate_run_identity(
            cand_dir,
            cell_id=1,
            start_rpt=200,
            theta_log10=[item.upper for item in load_li2025_7d_prior()],
        )

    # Matching inputs.json and 7D vector, but adjacent_rpt_mscc_summary.json from a different cell/RPT must be rejected.
    same_theta = [item.lower for item in load_li2025_7d_prior()]
    cross_cell_dir = tmp_path / "cross_cell_summary_cand"
    cross_cell_dir.mkdir()
    (cross_cell_dir / "inputs.json").write_text(
        json.dumps(
            {
                "cell_id": 8,
                "start_rpt_cycle": 400,
                "end_rpt_cycle": 500,
                "target_interval_seven_d_log10": same_theta,
            }
        ),
        encoding="utf-8",
    )
    (cross_cell_dir / "adjacent_rpt_mscc_summary.json").write_text(
        json.dumps(
            {
                "cell_id": 18,
                "start_rpt_cycle": 300,
                "end_rpt_cycle": 400,
                "seven_d_inference": {"seven_d_log10": same_theta},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="candidate summary identity"):
        predictor._validate_candidate_run_identity(
            cross_cell_dir,
            cell_id=8,
            start_rpt=400,
            end_rpt=500,
            theta_log10=same_theta,
        )

    # Matching inputs.json and summary cell/start_rpt, but wrong end_rpt_cycle or continuation checkpoint must be rejected.
    (cross_cell_dir / "adjacent_rpt_mscc_summary.json").write_text(
        json.dumps(
            {
                "cell_id": 8,
                "start_rpt_cycle": 400,
                "end_rpt_cycle": 450,
                "seven_d_inference": {"seven_d_log10": same_theta},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="candidate summary end_rpt_cycle"):
        predictor._validate_candidate_run_identity(
            cross_cell_dir,
            cell_id=8,
            start_rpt=400,
            end_rpt=500,
            theta_log10=same_theta,
        )
    (cross_cell_dir / "adjacent_rpt_mscc_summary.json").write_text(
        json.dumps(
            {
                "cell_id": 8,
                "start_rpt_cycle": 400,
                "end_rpt_cycle": 500,
                "seven_d_inference": {"seven_d_log10": same_theta},
            }
        ),
        encoding="utf-8",
    )
    (cross_cell_dir / "continuation_summary.json").write_text(
        json.dumps({"checkpoint": {"cell_id": 18, "rpt_cycle": 300}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="candidate continuation_summary.json checkpoint"):
        predictor._validate_candidate_run_identity(
            cross_cell_dir,
            cell_id=8,
            start_rpt=400,
            end_rpt=500,
            theta_log10=same_theta,
        )
