"""Check the frozen local-response design without running a DFN."""

import numpy as np
import json
from pathlib import Path
import pytest

from degradation.li2025_7d_parameters import PARAMETER_ORDER, load_li2025_7d_prior
from scripts.joule_mj1_7d_response import _complete_summary, _fixed_cases, _load_response_config, main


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
    root = Path(__file__).resolve().parents[1]
    original = _load_response_config(root / "configs/joule_mj1_7d_response.json")
    coupled = _load_response_config(root / "configs/joule_mj1_7d_coupled_response.json")
    for key in ("attempt_count", "perturbation_rule", "prior_config_sha256", "base_pilot_config_sha256"):
        assert coupled[key] == original[key]
    assert isinstance(coupled["execution_approved"], bool)
    assert coupled["maximum_rpt_discharge_attempts"] == 8
    assert coupled["maximum_m_cycle_attempts"] == 16
    assert coupled["conditions"]["external_dryout_and_accessible_inventory_feedback_applied"]
    assert coupled["conditions"]["rerun_rpt100_for_each_seven_d_vector"]


def test_unapproved_coupled_budget_cannot_enter_candidate_factory(tmp_path, monkeypatch):
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "configs/joule_mj1_7d_coupled_response.json").read_text())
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
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr("sys.argv", [
        "response", "--config", str(root / "configs/joule_mj1_7d_response.json"),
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
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "configs/joule_mj1_7d_coupled_response.json").read_text())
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
    root = Path(__file__).resolve().parents[1]
    original = _load_response_config(root / "configs/joule_mj1_7d_response.json")
    regression = _load_response_config(root / "configs/joule_mj1_7d_spatial_average_regression.json")
    assert regression["prior_config_sha256"] == original["prior_config_sha256"]
    assert regression["case_names"] == ["base", "negative_lam_rate"]
    assert regression["attempt_count"] == 2
    assert regression["maximum_rpt_discharge_attempts"] == 2
    assert regression["maximum_m_cycle_attempts"] == 4
    assert isinstance(regression["execution_approved"], bool)


def test_consumed_coupled_budget_cannot_be_reenabled_by_approval_flag_alone(tmp_path, monkeypatch):
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "configs/joule_mj1_7d_coupled_response.json").read_text())
    contract["execution_approved"] = True
    config_path = tmp_path / "consumed_fixture.json"
    config_path.write_text(json.dumps(contract))
    monkeypatch.setattr("sys.argv", ["response", "--config", str(config_path), "--output-dir", str(tmp_path)])
    monkeypatch.setattr(module, "_candidate", lambda *args, **kwargs: pytest.fail("consumed budget started"))
    with pytest.raises(ValueError, match="consumed"):
        main()


def test_unapproved_spatial_regression_does_not_activate_backport(tmp_path, monkeypatch):
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "configs/joule_mj1_7d_spatial_average_regression.json").read_text())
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
    import scripts.joule_mj1_7d_response as module

    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/joule_mj1_7d_spatial_average_regression.json").read_text())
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
