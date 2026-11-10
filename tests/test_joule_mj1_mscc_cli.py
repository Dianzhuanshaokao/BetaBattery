import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/joule_mj1_mscc.json"
SCRIPT_PATH = ROOT / "scripts/joule_mj1_mscc.py"


def _cli_module():
    spec = importlib.util.spec_from_file_location("joule_mj1_mscc_cli", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_validation_uses_prior_mode_because_rpt100_has_no_preceding_rpt():
    config = json.loads(CONFIG_PATH.read_text())

    source = config["source"]
    degradation = source["degradation"]
    assert source["dataset_role"] == "Joule-adapted"
    assert source["cell_id"] == 1
    assert source["rpt_cycle"] == 100
    assert source["source_member"] == "D/D_1.csv"
    assert source["initial_state"]["statistic"] == "posterior_mean"
    assert degradation["parameter_source"] == "registered_triangular_prior_mode"
    assert degradation["candidate_role"] == "explicit_prior_draw"
    assert degradation["applicable_rpt_cycle"] == 100
    assert degradation["preceding_rpt_available"] is False
    assert "selection_spec_path" not in degradation
    assert "draw_index" not in degradation
    assert degradation["parameter_coordinates"] == "log10"


def test_scope_is_one_prepare_and_two_three_cycle_branches():
    cli = _cli_module()
    config = cli.load_config(CONFIG_PATH)
    plan = cli.build_run_plan(config)

    assert plan["prepare_count"] == 1
    assert plan["cycles_per_branch"] == 3
    assert [branch["action"] for branch in plan["branches"]] == [
        [1.0, 1.0, 1.0, 1.0],
        [1.5, 1.0, 0.75, 0.5],
    ]
    assert [len(branch["cycles"]) for branch in plan["branches"]] == [3, 3]
    assert sum(len(branch["cycles"]) for branch in plan["branches"]) == 6


def test_cli_rejects_changes_to_the_fixed_action_pair(tmp_path):
    cli = _cli_module()
    config = json.loads(CONFIG_PATH.read_text())
    config["validation"]["branches"][1]["action"][3] = 0.75
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="fixed actions"):
        cli.load_config(path)


def test_config_preserves_mscc_limits_and_zero_reward():
    config = json.loads(CONFIG_PATH.read_text())

    protocol = config["protocol"]
    assert protocol["rated_capacity_ah"] == 3.5
    assert protocol["temperature_k"] == pytest.approx(298.15)
    assert protocol["soc_boundaries"] == [0.1, 0.2, 0.4, 0.6, 0.8]
    assert protocol["c_rate_min"] == [0.5, 0.5, 0.5, 0.5]
    assert protocol["c_rate_max"] == [2.0, 2.0, 1.5, 1.0]
    assert protocol["post_charge_tail"]["switch_to_cv"] == "soc_80pct_or_voltage_4p2v"
    assert "post_charge_stop_soc" not in protocol["post_charge_tail"]
    assert protocol["post_charge_tail"]["cv_cutoff_current_a"] == pytest.approx(0.175)
    assert config["environment"]["reward"] == 0.0
    assert config["environment"]["reward_enabled"] is False


def test_rpt200_study_config_accepts_100_and_1000_cycles_and_legacy_purpose(tmp_path):
    cli = _cli_module()
    config_path = ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json"
    for cycle_count in (100, 1000):
        config = json.loads(config_path.read_text())
        config["validation"]["branches"][0]["cycles"] = cycle_count
        path = tmp_path / f"rpt200_{cycle_count}.json"
        path.write_text(json.dumps(config))
        loaded = cli.load_rpt200_study_config(path)
        plan = cli.build_run_plan(loaded)

        assert loaded["source"]["rpt_cycle"] == 200
        assert loaded["source"]["degradation"]["parameter_source"] == "interval_posterior_mean"
        assert plan["prepare_count"] == 1
        assert [branch["action"] for branch in plan["branches"]] == [[1.5, 1.0, 0.75, 0.5]]
        assert [len(branch["cycles"]) for branch in plan["branches"]] == [cycle_count]

    legacy = json.loads(config_path.read_text())
    legacy["purpose"] = "cell1_rpt200_mscc_100cycles"
    legacy["validation"]["branches"][0]["cycles"] = 100
    legacy_path = tmp_path / "legacy_rpt200.json"
    legacy_path.write_text(json.dumps(legacy))
    assert len(cli.build_run_plan(cli.load_rpt200_study_config(legacy_path))["branches"][0]["cycles"]) == 100


@pytest.mark.parametrize("cycle_count", [True, 1000.0, 0, -1])
def test_rpt200_study_rejects_non_positive_or_non_integer_cycle_counts(tmp_path, cycle_count):
    cli = _cli_module()
    config = json.loads((ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json").read_text())
    config["validation"]["branches"][0]["cycles"] = cycle_count
    path = tmp_path / "invalid_cycles.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="positive integer"):
        cli.load_rpt200_study_config(path)


def test_rpt200_study_config_has_the_explicit_precomputed_interval_mean():
    cli = _cli_module()
    config = cli.load_rpt200_study_config(ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json")
    degradation = config["source"]["degradation"]

    assert degradation["theta_log10"] == [
        -17.84878198814392,
        -4.417028759479523,
        -6.632404381275177,
        -9.869258611679077,
        -14.198035718917847,
        -9.753960348129272,
        -22.991705774307253,
    ]
    assert degradation["posterior_sample_count"] == 1000
    assert degradation["posterior_seed"] == 1106


def test_rpt200_sample_count_and_seed_are_source_notes_not_runtime_gates(tmp_path):
    cli = _cli_module()
    config = json.loads((ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json").read_text())
    config["source"]["degradation"]["posterior_sample_count"] = 997
    config["source"]["degradation"]["posterior_seed"] = 23
    path = tmp_path / "source-notes.json"
    path.write_text(json.dumps(config))

    loaded = cli.load_rpt200_study_config(path)

    assert loaded["source"]["degradation"]["theta_log10"] == config["source"]["degradation"]["theta_log10"]


def test_rpt200_main_uses_configured_mean_without_sampling(tmp_path, monkeypatch):
    cli = _cli_module()
    calls = []

    def fake_run_validation(config, **kwargs):
        calls.append((config, kwargs))
        return 0

    monkeypatch.setattr(cli, "run_validation", fake_run_validation)
    output = tmp_path / "rpt200-run"
    exit_code = cli.main([
        "--config", str(ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json"),
        "--data-root", str(tmp_path / "data"),
        "--results-root", str(tmp_path / "results"),
        "--output-dir", str(output),
    ])

    assert exit_code == 0
    assert len(calls) == 1
    degradation = calls[0][0]["source"]["degradation"]
    assert degradation["theta_log10"] == json.loads(
        (ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json").read_text()
    )["source"]["degradation"]["theta_log10"]
    assert degradation["posterior_sample_count"] == 1000
    assert degradation["posterior_seed"] == 1106
    assert not (output / "interval_posterior_samples.npy").exists()


def test_input_loader_accepts_explicit_rpt100_200_posterior_mean(tmp_path, monkeypatch):
    from degradation import joule_mj1_mscc_inputs as inputs

    config = json.loads((ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json").read_text())
    theta = [-18.0, -4.28, -7.0, -10.0, -17.5, -8.55, -24.2]
    config["source"]["degradation"]["theta_log10"] = theta
    config["source"]["degradation"]["posterior_sample_count"] = 997
    config["source"]["degradation"]["posterior_seed"] = 23
    draw = _cell_1_rpt100_draw()
    draw = type(draw)(**{**draw.__dict__, "rpt_cycle": 200, "source_member": "DM/DM_1.csv"})
    monkeypatch.setattr(inputs, "load_cell_rpt_11d_draw", lambda *args, **kwargs: draw)

    selected = inputs.load_mscc_parameter_draws(
        config,
        project_root=ROOT,
        data_root=tmp_path / "data",
        results_root=tmp_path / "results",
    )

    assert selected.log10_7d_values == tuple(theta)
    assert selected.source["seven_d"]["start_rpt_cycle"] == 100
    assert selected.source["seven_d"]["end_rpt_cycle"] == 200
    assert selected.source["seven_d"]["applicable_rpt_cycle"] == 200
    assert selected.source["eleven_d"]["rpt_cycle"] == 200
    assert selected.source["seven_d"]["posterior_sample_count"] == 997
    assert selected.source["seven_d"]["posterior_seed"] == 23
    cli = _cli_module()
    output = tmp_path / "existing-run"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("existing result")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        cli.create_output_dir(output)

    assert marker.read_text() == "existing result"


def test_parser_exposes_explicit_roots_and_config():
    cli = _cli_module()
    parser = cli.build_parser()

    options = {option for action in parser._actions for option in action.option_strings}
    assert {"--config", "--data-root", "--results-root", "--output-dir"} <= options


def _cell_1_rpt100_draw():
    from degradation.joule_mj1_7d_fixed_parameters import CellRPT11DDraw

    return CellRPT11DDraw(
        draw_index=0,
        draw_count=1,
        parameter_names=("D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
                         "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init"),
        physical_values=(1.0,) * 11,
        cell_id=1,
        rpt_cycle=100,
        parameter_semantics="current_RPT_effective_parameters_not_BOL",
        source_member="D/D_1.csv",
        posterior_sha256=None,
        observation_sha256=None,
        training_manifest_sha256=None,
    )


def test_input_loader_uses_registered_prior_mode_at_rpt100(tmp_path, monkeypatch):
    from degradation import joule_mj1_mscc_inputs as inputs
    from degradation.li2025_7d_parameters import load_li2025_7d_prior

    config = json.loads(CONFIG_PATH.read_text())
    results_root = tmp_path / "results"
    data_root = tmp_path / "data"
    draw = _cell_1_rpt100_draw()
    calls = []

    def fake_11d_loader(project_root, cell_id, rpt_cycle, *, summary_path, records_path):
        calls.append((Path(project_root), cell_id, rpt_cycle, summary_path, records_path))
        return draw

    monkeypatch.setattr(inputs, "load_cell_rpt_11d_draw", fake_11d_loader)
    selected = inputs.load_mscc_parameter_draws(
        config,
        project_root=ROOT,
        data_root=data_root,
        results_root=results_root,
    )

    modes = tuple(spec.mode for spec in load_li2025_7d_prior())
    assert selected.eleven_d_draw is draw
    assert selected.log10_7d_values == modes
    assert calls == [(ROOT, 1, 100,
                      results_root / config["source"]["initial_state"]["summary_path"],
                      data_root / config["source"]["initial_state"]["records_path"])]
    assert selected.source["seven_d"]["parameter_source"] == "registered_triangular_prior_mode"
    assert selected.source["seven_d"]["preceding_rpt_available"] is False
    assert selected.source["seven_d"]["parameter_truth_available"] is False


def test_input_loader_rejects_interval_posterior_at_rpt100(tmp_path, monkeypatch):
    from degradation import joule_mj1_mscc_inputs as inputs

    config = json.loads(CONFIG_PATH.read_text())
    config["source"]["degradation"] = {
        "parameter_source": "interval_posterior",
        "candidate_role": "posterior_validation_draw",
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "draw_index": 0,
    }
    monkeypatch.setattr(inputs, "load_cell_rpt_11d_draw", lambda *args, **kwargs: _cell_1_rpt100_draw())

    with pytest.raises(ValueError, match="no preceding RPT"):
        inputs.load_mscc_parameter_draws(
            config,
            project_root=ROOT,
            data_root=tmp_path / "data",
            results_root=tmp_path / "results",
        )


def test_cli_runs_both_branches_through_one_prepared_environment(tmp_path, monkeypatch):
    cli = _cli_module()
    config = cli.load_config(CONFIG_PATH)
    protocol = {
        "nominal_capacity_ah": 3.5,
        "temperature_k": 298.15,
        "preparation": {
            "discharge_cc_c_rate": 0.1,
            "discharge_voltage_v": 2.5,
            "discharge_cv_voltage_v": 2.5,
            "discharge_cv_cutoff_current_a": 0.175,
            "recharge_cc_c_rate": 0.5,
            "recharge_target_soc_fraction": 0.1,
        },
        "charge": {
            "start_soc_fraction": 0.1,
            "stage_targets_soc_fraction": (0.2, 0.4, 0.6, 0.8),
            "action_bounds_c_rate": ((0.5, 2.0), (0.5, 2.0), (0.5, 1.5), (0.5, 1.0)),
            "pre_80_voltage_cutoff_v": 4.2,
            "cv_voltage_v": 4.2,
            "cv_cutoff_current_a": 0.175,
            "cv_stop": "current_below_0p05c",
        },
        "return_discharge": {"c_rate": 1.0, "target_soc_fraction": 0.1},
        "extra_rest_s": 0.0,
        "current_sign": "charge_positive_discharge_negative",
    }
    core_module = types.ModuleType("degradation.joule_mj1_mscc")
    core_module.MSCC_PROTOCOL = protocol
    env_module = types.ModuleType("rl.joule_mj1_mscc_env")
    env_state = {"factory_calls": 0, "reset_calls": 0, "actions": []}

    class _Result:
        def __init__(self, phase):
            self.phase = phase

        def as_record(self):
            return {
                "status": "completed",
                "phase": self.phase,
                "terminal_reason": "named_event_reached",
                "trajectory": [{"event": f"{self.phase}_completed"}],
                "failure_traceback": None,
            }

    class _FakeEnv:
        def __init__(self, *, engine_factory, max_episode_steps):
            assert max_episode_steps is None
            env_state["master"] = engine_factory()
            env_state["factory_calls"] += 1
            self.preparation = _Result("preparation")

        def reset(self):
            env_state["reset_calls"] += 1
            return {"soc_fraction": 0.1}, {"preparation_result": self.preparation}

        def step(self, action):
            env_state["actions"].append(action.tolist())
            return (
                {"soc_fraction": 0.1},
                0.0,
                False,
                False,
                {"engine_result": _Result("mscc_cycle")},
            )

    env_module.JouleMj1MSCCEnv = _FakeEnv
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_mscc", core_module)
    monkeypatch.setitem(sys.modules, "rl.joule_mj1_mscc_env", env_module)
    monkeypatch.setattr(cli, "_engine_inputs", lambda *args: (
        lambda: {"engine": "unprepared"},
        {"source": {"eleven_d": {}, "seven_d": {}}, "solver": {"kind": "IDAKLUSolver"}},
    ))
    output = cli.create_output_dir(tmp_path / "run")

    exit_code = cli.run_validation(
        config,
        project_root=ROOT,
        data_root=tmp_path / "data",
        results_root=tmp_path / "results",
        output_dir=output,
    )

    summary = json.loads((output / "summary.json").read_text())
    assert exit_code == 0
    assert summary["status"] == "completed"
    assert summary["attempted_cycle_count"] == 6
    assert summary["completed_cycle_count"] == 6
    assert [branch["lithium_balance_diagnostics"]["status"] for branch in summary["branches"]] == [
        "unavailable", "unavailable",
    ]
    assert summary["failed_cycle_count"] == 0
    assert summary["not_attempted_count"] == 0
    assert [branch["lithium_balance_diagnostics"]["status"] for branch in summary["branches"]] == [
        "unavailable", "unavailable",
    ]
    assert summary["attempted_prepare_count"] == 1
    assert summary["preparation_status"] == "completed"
    assert env_state["factory_calls"] == 1
    assert env_state["reset_calls"] == 2
    assert env_state["actions"] == [
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        [1.5, 1.0, 0.75, 0.5],
        [1.5, 1.0, 0.75, 0.5],
        [1.5, 1.0, 0.75, 0.5],
    ]
    assert (output / "preparation.json").is_file()
    assert len(list(output.glob("action_*_cycle_*.json"))) == 6


def test_cli_records_all_cycles_not_attempted_when_source_setup_fails(tmp_path, monkeypatch):
    cli = _cli_module()
    config = cli.load_config(CONFIG_PATH)

    def fail_source_setup(*args):
        raise FileNotFoundError("missing selected source")

    monkeypatch.setattr(cli, "_engine_inputs", fail_source_setup)
    output = cli.create_output_dir(tmp_path / "failed-run")

    exit_code = cli.run_validation(
        config,
        project_root=ROOT,
        data_root=tmp_path / "data",
        results_root=tmp_path / "results",
        output_dir=output,
    )

    summary = json.loads((output / "summary.json").read_text())
    cycle_files = sorted(output.glob("action_*_cycle_*.json"))
    assert exit_code != 0
    assert summary["status"] == "input_or_engine_setup_failed"
    assert summary["attempted_prepare_count"] == 0
    assert summary["not_attempted_count"] == 6
    assert len(cycle_files) == 6
    assert all(json.loads(path.read_text())["status"] == "not_attempted" for path in cycle_files)
    assert "missing selected source" in summary["setup_failure"]["traceback"]


def test_rpt200_failure_cycle_counts_reconcile_with_not_attempted_cycles(tmp_path, monkeypatch):
    cli = _cli_module()
    config = cli.load_rpt200_study_config(ROOT / "configs/joule_mj1_mscc_cell1_rpt200.json")
    config["validation"]["branches"][0]["cycles"] = 100
    core_module = types.ModuleType("degradation.joule_mj1_mscc")
    core_module.MSCC_PROTOCOL = {}
    env_module = types.ModuleType("rl.joule_mj1_mscc_env")

    class _Result:
        def __init__(self, status):
            self.status = status

        def as_record(self):
            return {
                "status": self.status,
                "phase": "preparation" if self.status == "completed" else "mscc_cycle",
                "terminal_reason": "named_event_reached" if self.status == "completed" else "solver_failure",
                "trajectory": [],
                "failure_traceback": None if self.status == "completed" else "fixture solver traceback",
            }

    class _FailAtCycle64Env:
        def __init__(self, *, engine_factory, max_episode_steps):
            assert max_episode_steps is None
            engine_factory()
            self.preparation = _Result("completed")
            self.cycle_number = 0

        def reset(self):
            return {"soc_fraction": 0.1}, {"preparation_result": self.preparation}

        def step(self, action):
            self.cycle_number += 1
            failed = self.cycle_number == 64
            return (
                {"soc_fraction": 0.1},
                0.0,
                False,
                failed,
                {"engine_result": _Result("solver_failure" if failed else "completed")},
            )

    env_module.JouleMj1MSCCEnv = _FailAtCycle64Env
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_mscc", core_module)
    monkeypatch.setitem(sys.modules, "rl.joule_mj1_mscc_env", env_module)
    monkeypatch.setattr(cli, "_protocol_matches_engine", lambda *args: True)
    monkeypatch.setattr(cli, "_engine_inputs", lambda *args: (
        lambda: None,
        {"source": {}, "solver": {"kind": "IDAKLUSolver"}},
    ))
    output = cli.create_output_dir(tmp_path / "rpt200-failed-run")

    exit_code = cli.run_validation(
        config,
        project_root=ROOT,
        data_root=tmp_path / "data",
        results_root=tmp_path / "results",
        output_dir=output,
    )

    summary = json.loads((output / "summary.json").read_text())
    branch_cycles = summary["branches"][0]["cycles"]
    readme = (output / "README.md").read_text()
    assert exit_code != 0
    assert summary["expected_cycle_count"] == 100
    assert summary["attempted_cycle_count"] == 64
    assert summary["completed_cycle_count"] == 63
    assert summary["failed_cycle_count"] == 1
    assert summary["not_attempted_count"] == 36
    assert summary["completed_cycle_count"] + summary["failed_cycle_count"] + summary["not_attempted_count"] == 100
    assert sum(cycle["status"] == "not_attempted" for cycle in branch_cycles) == 36
    assert json.loads((output / "action_1p5_1_0p75_0p5_cycle_064.json").read_text())["status"] == "solver_failure"
    assert "cell 1 / RPT200" in readme
    assert "100 圈" in readme


def _balance_cycle(cycle_number, inventory_residuals=(), whole_cell_residuals=(), *, status="completed"):
    trajectory = []
    for index in range(max(len(inventory_residuals), len(whole_cell_residuals))):
        step = {"phase": f"phase_{index}"}
        if index < len(inventory_residuals):
            residual = inventory_residuals[index]
            if residual is not None:
                step["dryout_observables"] = {"lithium_balance_diagnostics_mol": {
                    "inventory_vs_side_reactions_plus_lam_residual": residual,
                }}
        if index < len(whole_cell_residuals):
            step["whole_cell_lithium_balance_residual_mol"] = whole_cell_residuals[index]
        trajectory.append(step)
    return {
        "cycle_number": cycle_number,
        "status": status,
        "result": {"trajectory": trajectory},
    }


_LEDGER_FIELDS = (
    "inventory_loss",
    "total_lost_increment",
    "side_reaction_loss_increment",
    "lam_loss_increment",
)


def _ledger_cycle(cycle_number, batches, *, residual=0.0, status="completed"):
    trajectory = []
    for batch in batches:
        ledger = {
            name: batch[name] for name in _LEDGER_FIELDS if name in batch
        }
        ledger["inventory_vs_side_reactions_plus_lam_residual"] = batch.get(
            "residual", residual
        )
        trajectory.append({
            "dryout_observables": {"lithium_balance_diagnostics_mol": ledger},
        })
    return {
        "cycle_number": cycle_number,
        "status": status,
        "result": {"trajectory": trajectory},
    }


def test_branch_cumulative_ledger_sums_inventory_and_side_reaction_deltas():
    cli = _cli_module()
    cycles = [
        _ledger_cycle(1, [
            {
                "inventory_loss": -7.0e-6,
                "total_lost_increment": -7.0e-6,
                "side_reaction_loss_increment": -6.9e-6,
                "lam_loss_increment": 1.0e-12,
            },
            {
                "inventory_loss": 6.5e-6,
                "total_lost_increment": 6.5e-6,
                "side_reaction_loss_increment": 6.4e-6,
                "lam_loss_increment": 2.0e-12,
            },
        ]),
        _ledger_cycle(2, [
            {
                "inventory_loss": 1.0e-6,
                "total_lost_increment": 1.0e-6,
                "side_reaction_loss_increment": 0.9e-6,
                "lam_loss_increment": 3.0e-12,
            },
        ]),
    ]

    report = cli._lithium_balance_diagnostics(cycles, amount_tolerance_mol=2e-9)

    ledger = report["branch_cumulative_ledger"]
    assert ledger["status"] == "available"
    assert ledger["inventory_loss_mol"] == pytest.approx(0.5e-6)
    assert ledger["total_lost_mol"] == pytest.approx(0.5e-6)
    assert ledger["side_reaction_loss_mol"] == pytest.approx(0.4e-6)
    assert ledger["lam_loss_mol"] == pytest.approx(6.0e-12)
    assert ledger["batch_count"] == 3
    assert ledger["batch_missing_count"] == 0
    assert ledger["cycles_with_ledger"] == 2

    per_cycle = report["per_cycle"]
    assert per_cycle[0]["inventory_loss_signed_sum_mol"] == pytest.approx(-0.5e-6)
    assert per_cycle[0]["side_reaction_loss_signed_sum_mol"] == pytest.approx(-0.5e-6)
    assert per_cycle[1]["inventory_loss_signed_sum_mol"] == pytest.approx(1.0e-6)
    assert per_cycle[1]["lam_loss_signed_sum_mol"] == pytest.approx(3.0e-12)

    # The ledger is recorded, not a new acceptance gate.
    assert not any("exceed" in key or "tolerance" in key for key in ledger)
    assert report["amount_tolerance_mol"] == pytest.approx(2e-9)


def test_branch_cumulative_ledger_keeps_nonfinite_and_missing_values_null():
    cli = _cli_module()
    cycles = [
        _ledger_cycle(1, [
            {
                "inventory_loss": 1.0e-6,
                "total_lost_increment": 1.0e-6,
                "side_reaction_loss_increment": 1.0e-6,
                "lam_loss_increment": 0.0,
            },
            {
                "inventory_loss": float("nan"),
                "total_lost_increment": float("nan"),
                "side_reaction_loss_increment": float("nan"),
                "lam_loss_increment": float("nan"),
            },
        ]),
        _ledger_cycle(2, [{"residual": 0.0}]),
        {"cycle_number": 3, "status": "not_attempted"},
    ]

    report = cli._lithium_balance_diagnostics(cycles, amount_tolerance_mol=2e-9)

    ledger = report["branch_cumulative_ledger"]
    assert ledger["status"] == "partial"
    assert ledger["inventory_loss_mol"] == pytest.approx(1.0e-6)
    assert ledger["batch_count"] == 3
    assert ledger["batch_missing_count"] == 2
    assert ledger["cycles_with_ledger"] == 1
    assert report["per_cycle"][1]["inventory_loss_signed_sum_mol"] is None
    assert report["per_cycle"][2]["inventory_loss_signed_sum_mol"] is None
    assert report["coverage"]["cycles_not_attempted"] == 1


def test_branch_cumulative_ledger_is_branch_local():
    cli = _cli_module()
    first = cli._lithium_balance_diagnostics(
        [_ledger_cycle(1, [{
            "inventory_loss": 2.0e-6,
            "total_lost_increment": 2.0e-6,
            "side_reaction_loss_increment": 1.5e-6,
            "lam_loss_increment": 0.0,
        }])],
        amount_tolerance_mol=2e-9,
    )
    second = cli._lithium_balance_diagnostics(
        [_ledger_cycle(1, [{
            "inventory_loss": -3.0e-6,
            "total_lost_increment": -3.0e-6,
            "side_reaction_loss_increment": -2.5e-6,
            "lam_loss_increment": 0.0,
        }])],
        amount_tolerance_mol=2e-9,
    )

    assert first["branch_cumulative_ledger"]["inventory_loss_mol"] == pytest.approx(2.0e-6)
    assert second["branch_cumulative_ledger"]["inventory_loss_mol"] == pytest.approx(-3.0e-6)


def test_lithium_balance_diagnostics_keep_signed_cycle_and_whole_cell_sums_separate():
    cli = _cli_module()
    cycles = [
        _balance_cycle(1, [3e-9, None], [4e-10, None]),
        _balance_cycle(2, [-3e-9], [-1e-10]),
    ]

    report = cli._lithium_balance_diagnostics(cycles, amount_tolerance_mol=2e-9)

    per_cycle = report["per_cycle"]
    inventory = report["inventory_vs_side_reactions_plus_lam"]
    whole_cell = report["whole_cell_lithium_balance"]
    assert [cycle["inventory_residual_signed_sum_mol"] for cycle in per_cycle] == [3e-9, -3e-9]
    assert sum(cycle["inventory_residual_signed_sum_mol"] for cycle in per_cycle) == 0.0
    assert inventory["single_batch_count"] == 2
    assert inventory["max_abs_single_batch_residual_mol"] == 3e-9
    assert inventory["batches_exceeding_amount_tolerance"] == 2
    assert per_cycle[0]["inventory_batch_count"] == 1
    assert whole_cell["signed_cumulative_residual_mol"] == pytest.approx(3e-10)
    assert whole_cell["absolute_sum_residual_mol"] == pytest.approx(5e-10)
    assert report["coverage"]["inventory_cycles_missing_diagnostics"] == 0


def test_lithium_balance_diagnostics_are_branch_local_and_missing_values_stay_null():
    cli = _cli_module()
    branch_one = cli._lithium_balance_diagnostics(
        [_balance_cycle(1, [3e-9], [4e-10])], amount_tolerance_mol=2e-9
    )
    branch_two = cli._lithium_balance_diagnostics(
        [_balance_cycle(1, [-3e-9], [-1e-10])], amount_tolerance_mol=2e-9
    )
    missing = cli._lithium_balance_diagnostics(
        [
            _balance_cycle(1, [None], [None]),
            {"cycle_number": 2, "status": "not_attempted"},
        ],
        amount_tolerance_mol=2e-9,
    )

    assert branch_one["whole_cell_lithium_balance"]["signed_cumulative_residual_mol"] == pytest.approx(4e-10)
    assert branch_two["whole_cell_lithium_balance"]["signed_cumulative_residual_mol"] == pytest.approx(-1e-10)
    assert missing["status"] == "unavailable"
    assert missing["inventory_vs_side_reactions_plus_lam"]["max_abs_single_batch_residual_mol"] is None
    assert missing["inventory_vs_side_reactions_plus_lam"]["batches_exceeding_amount_tolerance"] is None
    assert missing["whole_cell_lithium_balance"]["signed_cumulative_residual_mol"] is None
    assert missing["whole_cell_lithium_balance"]["absolute_sum_residual_mol"] is None
    assert missing["coverage"]["inventory_cycles_missing_diagnostics"] == 1
    assert missing["coverage"]["cycles_not_attempted"] == 1


def test_lithium_balance_diagnostics_mark_missing_values_in_real_batch_records_partial():
    cli = _cli_module()
    cycle = {
        "cycle_number": 1,
        "status": "completed",
        "result": {"trajectory": [
            {
                "dryout_observables": {"lithium_balance_diagnostics_mol": {
                    "inventory_vs_side_reactions_plus_lam_residual": 1e-9,
                }},
                "whole_cell_lithium_balance_residual_mol": 1e-9,
            },
            {
                "dryout_observables": {"lithium_balance_diagnostics_mol": {
                    "inventory_vs_side_reactions_plus_lam_residual": float("nan"),
                }},
                "whole_cell_lithium_balance_residual_mol": float("nan"),
            },
        ]},
    }

    report = cli._lithium_balance_diagnostics([cycle], amount_tolerance_mol=2e-9)

    assert report["status"] == "partial"
    assert report["inventory_vs_side_reactions_plus_lam"]["status"] == "partial"
    assert report["inventory_vs_side_reactions_plus_lam"]["single_batch_count"] == 1
    assert report["inventory_vs_side_reactions_plus_lam"]["single_batch_missing_count"] == 1
    assert report["whole_cell_lithium_balance"]["status"] == "partial"
    assert report["whole_cell_lithium_balance"]["residual_count"] == 1
    assert report["whole_cell_lithium_balance"]["batch_missing_count"] == 1
