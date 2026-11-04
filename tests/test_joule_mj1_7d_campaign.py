"""New 7D campaign draws stay outside the closed 0–7 budget and the execution gate."""

import builtins
import json
from pathlib import Path

import pytest

from calibration.joule_mj1_7d_campaign import (
    campaign_candidate_ids,
    execute_campaign_candidate,
    plan_campaign,
)
from scripts.joule_mj1_7d_campaign import main as campaign_main


def _contract():
    return json.loads(Path("configs/joule_mj1_7d_candidate_campaign.json").read_text(encoding="utf-8"))


def test_plan_is_reproducible_and_starts_after_the_closed_ids():
    contract = _contract()
    first = plan_campaign(contract, "formal")
    second = plan_campaign(contract, "formal")
    pilot = plan_campaign(contract, "pilot")

    assert contract["execution_approved"] is False
    assert first["candidate_ids"] == list(range(8, 48))
    assert first["draws"][0]["seven_d_log10"] == second["draws"][0]["seven_d_log10"]
    assert first["draws"][0]["seven_d_log10"] != first["draws"][1]["seven_d_log10"]
    assert len(first["draws"][0]["seven_d_log10"]) == 7
    assert all(map(lambda value: value == value, first["draws"][0]["seven_d_log10"]))
    assert first["generator_fingerprint"] != "40196_legacy_voltage_format_g"
    assert first["continues_closed_budget_state"] is False
    assert first["parameter_truth_available"] is False
    assert pilot["candidate_ids"] == [8]


def test_closed_candidate_ids_are_rejected():
    contract = _contract()
    contract["candidate_id_start"] = 7

    with pytest.raises(ValueError, match="8"):
        campaign_candidate_ids(contract, "pilot")


def test_execution_refuses_before_the_runner():
    called = []

    with pytest.raises(PermissionError, match="execution_approved"):
        execute_campaign_candidate(
            _contract(), 8, runner=lambda draw: called.append(draw),
        )

    assert called == []


def test_cli_plan_does_not_execute_and_unapproved_execute_imports_no_pybamm(tmp_path, monkeypatch):
    plan_dir = tmp_path / "plan"
    code = campaign_main([
        "--config", "configs/joule_mj1_7d_candidate_campaign.json",
        "--output-dir", str(plan_dir),
        "--scope", "pilot",
    ])
    plan = json.loads((plan_dir / "campaign_plan.json").read_text(encoding="utf-8"))
    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "pybamm" or name.startswith("pybamm."):
            raise AssertionError("pybamm imported before authorization")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    execute_dir = tmp_path / "execute"
    refused = campaign_main([
        "--config", "configs/joule_mj1_7d_candidate_campaign.json",
        "--output-dir", str(execute_dir),
        "--scope", "pilot",
        "--candidate-id", "8",
        "--execute",
    ])

    assert code == 0
    assert plan["candidate_ids"] == [8]
    assert plan["execution_approved"] is False
    assert refused == 2
    assert not execute_dir.exists()
