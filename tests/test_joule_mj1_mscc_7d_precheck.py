from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from calibration.joule_mj1_mscc_7d_precheck import (
    DEFAULT_OBS_NOISE_SCALES,
    FORBIDDEN_ORACLE_FIELDS,
    OBSERVABLE_NAMES,
    evaluate_mscc_7d_identifiability,
    extract_mscc_external_observables,
    generate_mscc_7d_precheck_design,
    run_mscc_7d_precheck,
)
from degradation.joule_mj1_mscc import MSCC_ACTION_BOUNDS
from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior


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
    from calibration.joule_mj1_mscc_7d_precheck import _default_real_engine_builder
    import degradation.joule_mj1_endpoint_continuation as cont_mod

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
        data_dir=ROOT / "data",
        results_dir=ROOT / "results",
        simulation_config_path=ROOT / "configs" / "joule_mj1_7d_simulation.json",
        eleven_d_prior_config_path=ROOT / "configs" / "sbi_0p1c_prior.json",
    )
    assert engine is dummy_engine
    assert dummy_engine.prepared is True
    assert captured["kwargs"]["engine_kwargs"]["seven_d_source"]["role"] == "feasibility_seed"

    import degradation.joule_mj1_adjacent_rpt_mscc as adj_mod
    import degradation.joule_mj1_endpoint_state as state_mod

    explicit_ckpt = tmp_path / "explicit_rpt200_checkpoint.json"
    explicit_ckpt.write_text("{}", encoding="utf-8")
    seen_ckpt_paths: list[Path] = []
    orig_load = state_mod.load_endpoint_checkpoint
    default_rpt200_ckpt = adj_mod.resolve_endpoint_checkpoint_path(
        results_dir=ROOT / "results",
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
        data_dir=ROOT / "data",
        results_dir=ROOT / "results",
        simulation_config_path=ROOT / "configs" / "joule_mj1_7d_simulation.json",
        eleven_d_prior_config_path=ROOT / "configs" / "sbi_0p1c_prior.json",
    )
    assert engine_explicit is dummy_engine
    assert seen_ckpt_paths == [explicit_ckpt.resolve()]


def test_sharded_prepare_worker_aggregate_matches_sequential_and_cli_modes(tmp_path: Path, capsys: Any) -> None:
    import importlib.util
    from calibration.joule_mj1_mscc_7d_precheck import (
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

