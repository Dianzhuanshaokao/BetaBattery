"""Check the frozen local-response design without running a DFN."""

import numpy as np
import json
from pathlib import Path
import pytest

from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior
from scripts.template.joule_mj1_7d_response import _complete_summary, _fixed_cases, _load_response_config, main


def test_fixed_cases_include_baseline_and_exactly_one_perturbation_per_coordinate():
    specs = load_li2025_7d_prior()
    mode = np.array([spec.mode for spec in specs])
    original = mode.copy()
    cases = _fixed_cases(specs, mode)
    assert len(cases) == 8
    assert cases[0][0:2] == ("base", None)
    np.testing.assert_array_equal(cases[0][2], mode)
    for index, (name, changed, vector) in enumerate(cases[1:]):
        assert name == PARAMETER_ORDER[index]
        assert changed == index
        assert vector[index] == (specs[index].mode + specs[index].upper) / 2
        np.testing.assert_array_equal(np.delete(vector, index), np.delete(mode, index))
    np.testing.assert_array_equal(mode, original)
    cases[0][2][0] += 1
    np.testing.assert_array_equal(mode, original)


def test_coupled_contract_inherits_frozen_case_design_and_has_distinct_budget():
    root = Path(__file__).resolve().parents[2]
    original = _load_response_config(root / "configs/template/joule_mj1_7d_response.json")
    coupled = _load_response_config(root / "configs/template/joule_mj1_7d_coupled_response.json")
    for key in ("attempt_count", "perturbation_rule", "prior_config_sha256", "base_pilot_config_sha256"):
        assert coupled[key] == original[key]
    assert isinstance(coupled["execution_approved"], bool)
    assert coupled["maximum_rpt_discharge_attempts"] == 8
    assert coupled["maximum_m_cycle_attempts"] == 16
    assert coupled["conditions"]["external_dryout_and_accessible_inventory_feedback_applied"]
    assert coupled["conditions"]["rerun_rpt100_for_each_seven_d_vector"]


def test_unapproved_coupled_budget_cannot_enter_candidate_factory(tmp_path, monkeypatch):
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/template/joule_mj1_7d_coupled_response.json").read_text())
    contract["execution_approved"] = False
    config_path = tmp_path / "unapproved_fixture.json"
    config_path.write_text(json.dumps(contract))
    monkeypatch.setattr("sys.argv", [
        "response", "--config", str(config_path),
        "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("unapproved simulation started"))
    with pytest.raises(ValueError, match="CPU budget is not approved"):
        main()
    assert not (tmp_path / "summary.json").exists()


def test_consumed_legacy_budget_cannot_enter_candidate_factory(tmp_path, monkeypatch):
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setattr("sys.argv", [
        "response", "--config", str(root / "configs/template/joule_mj1_7d_response.json"),
        "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("consumed simulation budget reused"))
    with pytest.raises(ValueError, match="consumed by job 38666"):
        main()


@pytest.mark.parametrize("attempts,code,status", [
    ([{"status": "completed_physical_state_valid"}], 0, "all_fixed_attempts_terminal"),
    ([{"status": "cycle_solver_failed"}], 0, "all_fixed_attempts_terminal"),
    ([{"status": "failed", "exception": "KeyError: missing input"}], 1, "fixed_attempts_terminal_with_execution_errors"),
])
def test_execution_exception_is_distinct_from_a_recorded_numerical_failure(attempts, code, status):
    summary = {"attempts": attempts}
    assert _complete_summary(summary) == code
    assert summary["status"] == status
    assert summary["execution_error_attempt_count"] == int(code != 0)


def test_attempt_is_persisted_before_candidate_work(tmp_path, monkeypatch):
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/template/joule_mj1_7d_coupled_response.json").read_text())
    contract["execution_approved"] = True  # Test fixture; all candidate work is replaced below.
    contract.pop("budget_consumed", None)
    config_path = tmp_path / "approved_fixture.json"
    config_path.write_text(json.dumps(contract))
    monkeypatch.setattr("sys.argv", [
        "response", "--config", str(config_path), "--output-dir", str(tmp_path),
    ])

    def inspect_started_attempt(*args, **kwargs):
        recorded = json.loads((tmp_path / "summary.json").read_text())
        assert recorded["status"] == "in_progress"
        assert recorded["attempts"][0]["case_index"] == 0
        assert recorded["attempts"][0]["status"] == "running"
        raise SystemExit(99)

    monkeypatch.setattr(module, "_candidate", inspect_started_attempt)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 99
    with pytest.raises(FileExistsError):
        main()


def test_spatial_average_contract_reuses_only_two_registered_cases():
    root = Path(__file__).resolve().parents[2]
    original = _load_response_config(root / "configs/template/joule_mj1_7d_response.json")
    regression = _load_response_config(root / "configs/template/joule_mj1_7d_spatial_average_regression.json")
    assert regression["prior_config_sha256"] == original["prior_config_sha256"]
    assert regression["case_names"] == ["base", "negative_lam_rate"]
    assert regression["attempt_count"] == 2
    assert regression["maximum_rpt_discharge_attempts"] == 2
    assert regression["maximum_m_cycle_attempts"] == 4
    assert isinstance(regression["execution_approved"], bool)


def test_consumed_coupled_budget_cannot_be_reenabled_by_approval_flag_alone(tmp_path, monkeypatch):
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/template/joule_mj1_7d_coupled_response.json").read_text())
    contract["execution_approved"] = True
    config_path = tmp_path / "consumed_fixture.json"
    config_path.write_text(json.dumps(contract))
    monkeypatch.setattr("sys.argv", ["response", "--config", str(config_path), "--output-dir", str(tmp_path)])
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("consumed budget started"))
    with pytest.raises(ValueError, match="consumed"):
        main()


def test_unapproved_spatial_regression_does_not_activate_backport(tmp_path, monkeypatch):
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    contract = json.loads((root / "configs/template/joule_mj1_7d_spatial_average_regression.json").read_text())
    contract["execution_approved"] = False
    config_path = tmp_path / "unapproved_spatial_fixture.json"
    config_path.write_text(json.dumps(contract))
    monkeypatch.setattr("sys.argv", [
        "response", "--config", str(config_path),
        "--output-dir", str(tmp_path),
    ])
    monkeypatch.setattr(module, "corrected_spatial_averages", lambda: pytest.fail("unapproved backend activated"))
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("unapproved regression started"))
    with pytest.raises(ValueError, match="CPU budget is not approved"):
        main()


def test_two_case_execution_scope_keeps_backport_active_and_restores_it(tmp_path, monkeypatch):
    import pybamm
    import pybamm.expression_tree.averages as averages
    import scripts.template.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/template/joule_mj1_7d_spatial_average_regression.json").read_text())
    config["execution_approved"] = True  # Mocked candidate factory, no numerical execution.
    config.pop("budget_consumed", None)
    config_path = tmp_path / "approved_regression_fixture.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr("sys.argv", ["response", "--config", str(config_path), "--output-dir", str(tmp_path)])
    original = averages._is_independent_of

    def inspect_scope(*args, **kwargs):
        field = pybamm.Variable("probe", domain="negative particle", auxiliary_domains={"secondary": "negative electrode"})
        assert not averages.XAverage.symbol_is_constant(field)
        recorded = json.loads((tmp_path / "summary.json").read_text())
        assert recorded["planned_attempt_count"] == 2
        assert recorded["spatial_average_backend"] == "upstream_5813_backport_for_26.4.3"
        raise SystemExit(99)

    monkeypatch.setattr(module, "_candidate", inspect_scope)
    with pytest.raises(SystemExit):
        main()
    assert averages._is_independent_of is original


@pytest.mark.parametrize("rpt_boundary_accepted", [True, False])
def test_coupled_rejections_retain_only_accepted_metrics_and_partial_observation_report(
    tmp_path, monkeypatch, rpt_boundary_accepted,
):
    from dataclasses import dataclass, field
    from types import SimpleNamespace

    import scripts.template.joule_mj1_7d_response as module

    @dataclass
    class DryIncrement:
        amount: float = 0.25

    @dataclass
    class LocalState:
        pore_volume_m3: float = 1.0

    @dataclass
    class BoundaryState:
        accessible_fraction: float = 0.9
        dry_solid_increment: DryIncrement = field(default_factory=DryIncrement)
        local: LocalState = field(default_factory=LocalState)

    @dataclass
    class Transfer:
        wetted: float = 0.0

    @dataclass
    class BoundaryTransition:
        accepted: bool = True
        state: BoundaryState = field(default_factory=BoundaryState)
        diagnostics: dict = field(default_factory=lambda: {"old_accessible_fraction": 1.0})
        source_dfn_end_liquid_lithium_mol: float = 1.0
        target_mixed_liquid_lithium_mol: float = 1.0
        solid_transfer: Transfer = field(default_factory=Transfer)

    initial_transition = BoundaryTransition(accepted=rpt_boundary_accepted)
    accepted_transition = BoundaryTransition(state=BoundaryState(accessible_fraction=0.8))
    coupled_results = iter([
        {
            "forward": {
                "status": "completed", "cycle": 101,
                "continuation_solution": SimpleNamespace(last_state=object()),
                "continuation_state_provenance": {"source": "accepted"},
            },
            "boundary_update": accepted_transition,
            "accepted_for_continuation": True,
            "status": "completed",
            "cycle_number": 101,
            "whole_cell_lithium_balance_residual_mol": 1e-9,
            "dryout_observables": {"cycle": 101},
            "mechanical_lam_increment_mol": 0.0,
        },
        {
            "forward": {"status": "cycle_solver_failed", "cycle": 102},
            "accepted_for_continuation": False,
            "status": "cycle_solver_failed",
            "cycle_number": 102,
        },
    ])

    class FakeForward:
        def __init__(self, **kwargs):
            pass

        def run_coupled_m_cycle(self, **kwargs):
            return next(coupled_results)

    observations = object()
    prediction_inputs = {}
    comparison_inputs = {}
    monkeypatch.setattr(module, "AccessibleDomainBoundary", lambda *args: object())
    monkeypatch.setattr(module, "DryoutBoundary", SimpleNamespace(from_seed=lambda values: object()))
    monkeypatch.setattr(module, "SolidLithiumInventory", lambda **values: object())
    monkeypatch.setattr(module, "JouleMj1WettedDomainForward", FakeForward)
    monkeypatch.setattr(module, "WettedDomainHandoff", lambda *args: object())
    monkeypatch.setattr(module, "build_joule_mj1_wetted_domain_dfn", lambda: SimpleNamespace(
        set_initial_conditions_from=lambda *args, **kwargs: None,
    ))
    monkeypatch.setattr(module, "evaluate_wetted_initial_state", lambda *args, **kwargs: {
        "solid_lithium_mol": {},
    })
    monkeypatch.setattr(module, "advance_accessible_domain_boundary", lambda *args, **kwargs: initial_transition)
    monkeypatch.setattr(module, "cache_physical_state", lambda state: None)
    monkeypatch.setattr(module, "_record", lambda solved, name, arrays: {"status": solved["status"]})
    monkeypatch.setattr(module, "_metrics", lambda rpt, solved, rpt_obs, m_obs: {
        "m101_probe": solved["cycle"],
    })
    monkeypatch.setattr(module, "_save_accepted_response_state", lambda solved, record, output_dir, name: solved[
        "continuation_solution"
    ])
    monkeypatch.setattr(module, "load_cell_1_7d_candidate_observations", lambda: observations)

    def build_prediction(observed, *, cycling_results, rpt_results):
        prediction_inputs["cycles"] = cycling_results
        prediction_inputs["rpt"] = rpt_results
        return {"axis": np.asarray([0, 100, 101]), "values": np.asarray([0.0, 1.0, 2.0])}

    def compare_prediction(observed, prediction, *, require_complete):
        comparison_inputs["require_complete"] = require_complete
        comparison_inputs["prediction"] = prediction
        return {"accepted_cycle_count": len(prediction_inputs["cycles"])}

    monkeypatch.setattr(module, "build_cell_1_7d_candidate_prediction", build_prediction)
    monkeypatch.setattr(module, "compare_cell_1_7d_candidate_prediction", compare_prediction)

    rpt = {
        "continuation_solution": SimpleNamespace(last_state=object()),
        "continuation_state_provenance": {"source": "rpt"},
    }
    rpt_obs = {"loss_increments_mol": {
        "negative_lam_lithium_loss_mol": 0.0,
        "positive_lam_lithium_loss_mol": 0.0,
    }}
    config = {
        "seven_d_log10": [0.0] * 7,
        "reservoir_state": {"values": {}},
        "solver": {"rtol": 1e-3, "atol": 1e-3},
    }
    domain = {
        "accessible_domain_seed": {
            "accessible_fraction": 1.0,
            "dry_pore_volume_m3": 0.0,
            "dry_solid_increment_mol": {},
        },
        "ec_partial_molar_volume_m3_mol": 1.0,
        "amount_tolerance_mol": 1e-6,
        "volume_tolerance_m3": 1e-9,
        "cycles": [101, 102],
    }
    template = SimpleNamespace(
        parameter_values={}, solver=object(), var_pts={}, max_step_duration=1.0,
    )
    attempt = {"case": "base"}

    status = module._run_coupled_cycles(
        SimpleNamespace(parameter_values={}), template, config, domain, rpt, rpt_obs,
        attempt, {}, output_dir=tmp_path, publish_progress=lambda: None,
    )

    if not rpt_boundary_accepted:
        assert status == "rpt_boundary_rejected"
        assert "metrics" not in attempt
        assert "cycles" not in attempt
        assert prediction_inputs == {}
        assert comparison_inputs == {}
        return

    assert status == "cycle_solver_failed"
    assert attempt["metrics"]["m101_probe"] == 101
    assert not any(key.startswith("m102_") for key in attempt["metrics"])
    assert [cycle["cycle_number"] for cycle in prediction_inputs["cycles"]] == [101]
    assert prediction_inputs["rpt"][0]["cycle_number"] == 100
    assert comparison_inputs["require_complete"] is False
    assert attempt["observation_prediction"]["axis"] == [0, 100, 101]
    assert attempt["observation_prediction"]["values"] == [0.0, 1.0, 2.0]
    assert attempt["observation_comparison"] == {"accepted_cycle_count": 1}


def test_metric_difference_report_uses_common_cycles_and_lists_unavailable_base_keys():
    import scripts.template.joule_mj1_7d_response as module

    report = module._metric_difference_report(
        {"m101_capacity": 4.0, "m102_capacity": 8.0},
        {"m101_capacity": 3.0},
    )
    assert report == {
        "metric_difference_from_base": {"m101_capacity": 1.0},
        "metric_difference_unavailable_from_base": ["m102_capacity"],
    }

    complete = module._metric_difference_report(
        {"m101_capacity": 4.0, "m102_capacity": 8.0},
        {"m101_capacity": 3.0, "m102_capacity": 6.0},
    )
    assert complete == {
        "metric_difference_from_base": {"m101_capacity": 1.0, "m102_capacity": 2.0},
        "metric_difference_unavailable_from_base": [],
    }
