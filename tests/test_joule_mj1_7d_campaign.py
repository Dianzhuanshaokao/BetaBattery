"""New 7D campaign draws stay outside the closed 0–7 budget and the execution gate."""

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from calibration.joule_mj1_7d_campaign import (
    campaign_candidate_ids,
    execute_campaign_candidate,
    plan_campaign,
)
from scripts import joule_mj1_7d_simulate as simulate
from scripts.joule_mj1_7d_campaign import main as campaign_main
from scripts.joule_mj1_7d_campaign import run_forward_draw


def _contract():
    return json.loads(Path("configs/internal/joule_mj1_7d_candidate_campaign.json").read_text(encoding="utf-8"))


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
        "--config", "configs/internal/joule_mj1_7d_candidate_campaign.json",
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
        "--config", "configs/internal/joule_mj1_7d_candidate_campaign.json",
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


def _completion(cycle):
    return {
        "kind": "rpt_complete",
        "cycle": cycle,
        "source_matched": False,
        "record": {
            "status": "completed",
            "cell_id": 1,
            "rpt_cycle": cycle,
            "full_rpt_protocol_complete": True,
            "accepted_batch_count": 20 if cycle == 100 else 38,
            "completed_step_count": 74 if cycle == 100 else 144,
        },
    }


def _batch(cycle, batch_index):
    return {
        "kind": "rpt_batch",
        "cycle": cycle,
        "source_matched": False,
        "record": {
            "forward": {"status": "completed"},
            "batch": {"batch_index": batch_index},
        },
    }


def _m_cycle(cycle):
    return {
        "kind": "m_cycle",
        "cycle": cycle,
        "source_matched": False,
        "record": {"forward": {"status": "completed"}},
    }


def _install_campaign_stubs(monkeypatch, simulator):
    monkeypatch.setattr(simulate, "_validate_common_source_contract", lambda *args, **kwargs: {})
    monkeypatch.setattr(simulate, "_build_fixed_inputs", lambda *args, **kwargs: {})
    monkeypatch.setattr(simulate, "_attach_solver_factory", lambda *args, **kwargs: [])
    monkeypatch.setitem(
        sys.modules,
        "calibration.joule_mj1_7d_simulator",
        SimpleNamespace(simulate_cell_1_7d_candidate=simulator),
    )


def _pilot_draw():
    return {
        "candidate_id": 8,
        "seven_d_log10": [-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.2],
        "generator_fingerprint": "campaign-persist-stub",
        "seed_sequence": [8, 1, 1],
    }


def test_campaign_persist_continues_after_rpt_complete_into_later_cycles(tmp_path, monkeypatch):
    """Drive the campaign closure with the callback sequence the trajectory emits."""
    written = []

    def fake_writer(output, kind, record, solved, name):
        written.append((kind, name, solved.get("continuation_solution")))
        return {"kind": kind, "name": name}

    monkeypatch.setitem(
        sys.modules,
        "scripts.joule_mj1_7d_acceptance",
        SimpleNamespace(save_to_rpt200_acceptance=fake_writer),
    )
    state = object()
    events = [
        _batch(100, 19),
        _completion(100),
        _m_cycle(101),
        _completion(200),
        _m_cycle(201),
        _batch(300, 0),
        _completion(300),
        _batch(400, 0),
        _completion(400),
        _batch(500, 37),
        _completion(500),
    ]

    def simulator(**kwargs):
        for event in events:
            kwargs["on_accepted_step"](event, state)
        return {
            "status": "completed",
            "trajectory": {
                "status": "completed",
                "full_cell_1_trajectory_complete": True,
            },
            "prediction": {},
            "comparison": {},
        }

    _install_campaign_stubs(monkeypatch, simulator)
    output = tmp_path / "candidate_08"
    code = run_forward_draw(
        _pilot_draw(),
        output_dir=output,
        data_root=None,
        results_root=None,
        simulation_config=Path("configs/joule_mj1_7d_simulation.json"),
    )

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    terminal = json.loads((output / "terminal.json").read_text(encoding="utf-8"))
    assert code == 0
    assert [item[0:2] for item in written] == [
        ("accepted_rpt100_batch", "rpt100_batch_19"),
        ("accepted_m_cycle", "m_cycle_101"),
        ("accepted_m_cycle", "m_cycle_201"),
        ("accepted_rpt300_batch", "rpt300_batch_00"),
        ("accepted_rpt400_batch", "rpt400_batch_00"),
        ("accepted_rpt500_batch", "rpt500_batch_37"),
    ]
    assert all(item[2] is state for item in written)
    assert all("complete" not in item[1] for item in written)
    assert summary["scientific_acceptance"] is False
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert summary["likelihood_defined"] is False
    assert summary["dataset_identity"] == "joule_adapted"
    assert summary["full_cell_1_trajectory_complete"] is True
    assert terminal["status"] == "completed"
    assert terminal["full_cell_1_trajectory_complete"] is True
    assert terminal["attempt_policy"] == "one_attempt_no_refill"
    assert terminal["parameter_truth_available"] is False
    assert terminal["verdict_emitted"] is False


def test_campaign_persist_rejects_an_unknown_callback_kind(tmp_path, monkeypatch):
    written = []
    reached_after_callback = []

    def fake_writer(output, kind, record, solved, name):
        written.append(name)
        return {"kind": kind, "name": name}

    monkeypatch.setitem(
        sys.modules,
        "scripts.joule_mj1_7d_acceptance",
        SimpleNamespace(save_to_rpt200_acceptance=fake_writer),
    )

    def simulator(**kwargs):
        kwargs["on_accepted_step"](
            {"kind": "not_a_step", "cycle": 100, "record": {"forward": {}}},
            object(),
        )
        reached_after_callback.append(True)
        return {
            "status": "completed",
            "trajectory": {"full_cell_1_trajectory_complete": True},
        }

    _install_campaign_stubs(monkeypatch, simulator)
    output = tmp_path / "candidate_08"
    code = run_forward_draw(
        _pilot_draw(),
        output_dir=output,
        data_root=None,
        results_root=None,
        simulation_config=Path("configs/joule_mj1_7d_simulation.json"),
    )

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    terminal = json.loads((output / "terminal.json").read_text(encoding="utf-8"))
    assert code == 1
    assert reached_after_callback == []
    assert written == []
    assert "unsupported accepted-step callback kind: 'not_a_step'" in summary["failure_traceback"]
    assert summary["scientific_acceptance"] is False
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False
    assert terminal["status"] == "stopped_at_candidate_exception"
    assert terminal["full_cell_1_trajectory_complete"] is False
    assert terminal["parameter_truth_available"] is False
    assert terminal["verdict_emitted"] is False


def test_campaign_pilot_sbatch_does_not_pin_a_node():
    script = Path("slurm/joule_mj1_7d_campaign_pilot.sbatch").read_text(encoding="utf-8")
    nodelist_directives = [
        line for line in script.splitlines()
        if line.startswith("#SBATCH") and "nodelist" in line
    ]
    assert nodelist_directives == []
    assert "CAMPAIGN_CONFIG" in script
    assert "PYTHONPATH=src:." in script
    assert "/home/zxsun/miniconda3/envs/pp/bin/python" in script
