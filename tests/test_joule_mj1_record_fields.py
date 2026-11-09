"""Nested acceptance flags accept dicts and frozen dataclass records."""

from dataclasses import dataclass
from pathlib import Path

from degradation.joule_mj1_record_fields import nested_flag


@dataclass(frozen=True)
class _Boundary:
    accepted: bool


@dataclass(frozen=True)
class _Dryout:
    physical_state_valid: bool


def test_nested_flag_reads_dataclass_and_mapping_records():
    accepted = {
        "boundary_update": _Boundary(True),
        "dryout_observables": _Dryout(True),
    }
    rejected = {"boundary_update": _Boundary(False), "dryout_observables": {"physical_state_valid": False}}

    assert nested_flag(accepted, "boundary_update", "accepted") is True
    assert nested_flag(accepted, "dryout_observables", "physical_state_valid") is True
    assert nested_flag({"boundary_update": {"accepted": True}}, "boundary_update", "accepted") is True
    assert nested_flag(rejected, "boundary_update", "accepted") is False
    assert nested_flag(rejected, "dryout_observables", "physical_state_valid") is False
    assert nested_flag({}, "boundary_update", "accepted") is False
    assert nested_flag({"boundary_update": object()}, "boundary_update", "accepted") is False


def test_live_record_checks_no_longer_call_get_on_boundary_update():
    runner = Path("src/calibration/joule_mj1_7d_interval_runner.py").read_text(encoding="utf-8")
    comparison = Path("src/degradation/joule_mj1_7d_comparison.py").read_text(encoding="utf-8")

    assert 'boundary_update", {}).get' not in runner
    assert 'dryout_observables", {}).get' not in runner
    assert 'boundary_update", {}).get' not in comparison
    assert runner.count('nested_flag(record, "boundary_update", "accepted")') == 0
    assert comparison.count('nested_flag(record, "boundary_update", "accepted")') == 1
