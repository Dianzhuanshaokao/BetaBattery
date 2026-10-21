"""Verify pore scope conversion without scaling Li amounts twice."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_forward import (
    JouleMj1WettedDomainForward, WettedDomainHandoff, scope_wetted_domain_observables,
)
from degradation.joule_mj1_dryout_bridge import DryoutBoundary
from degradation.joule_mj1_wetted_domain_boundary import AccessibleDomainBoundary


def test_accessible_and_full_physical_pores_are_distinct_and_li_is_not_rescaled():
    observed = {
        "pore_volume_m3": [4e-6, 3.9e-6],
        "liquid_filled_pore_volume_m3": None,
        "porosity_semantics": "structural_fully_wetted_model",
        "endpoint_values": {"electrolyte_lithium_mol": [0.005, 0.0049]},
        "loss_increments_mol": {"planar_sei_lithium_loss_mol": 1e-6},
        "physical_state_valid": True,
    }
    original = deepcopy(observed)
    result = scope_wetted_domain_observables(observed, accessible_fraction=0.5, dry_pore_volume_m3=1e-6)
    assert result["pore_volume_m3"] == pytest.approx([2e-6, 1.95e-6])
    assert result["liquid_filled_pore_volume_m3"] == pytest.approx([2e-6, 1.95e-6])
    assert result["physical_total_pore_volume_m3"] == pytest.approx([3e-6, 2.95e-6])
    assert result["endpoint_values"] == observed["endpoint_values"]
    assert result["loss_increments_mol"] == observed["loss_increments_mol"]
    assert observed == original
    with pytest.raises(ValueError, match="scope"):
        scope_wetted_domain_observables(result, accessible_fraction=0.5, dry_pore_volume_m3=1e-6)


@pytest.mark.parametrize("fraction,dry", [(0, 0), (1.1, 0), (0.5, -1e-9)])
def test_invalid_domain_geometry_is_rejected(fraction, dry):
    with pytest.raises(ValueError):
        scope_wetted_domain_observables(
            {"pore_volume_m3": [1, 1], "liquid_filled_pore_volume_m3": None},
            accessible_fraction=fraction, dry_pore_volume_m3=dry,
        )


@pytest.mark.parametrize("changes", [
    {"target_pore_volume_m3": float("nan")},
    {"target_liquid_lithium_mol": 0},
    {"target_fraction": 1.1},
    {"source_fraction": 0.5, "target_fraction": 0.8},
])
def test_handoff_rejects_nonfinite_amounts_and_unresolved_rewetting(changes):
    values = dict(
        source_fraction=1, target_fraction=0.8,
        source_liquid_lithium_mol=0.005, target_liquid_lithium_mol=0.005,
        target_pore_volume_m3=4e-6,
        target_solid_lithium=SolidLithiumInventory(0.08, 0.07, 1e-4, 1e-4, 1e-6, 1e-6),
    )
    values.update(changes)
    with pytest.raises(ValueError):
        WettedDomainHandoff(**values)


@pytest.fixture
def coupled_case(monkeypatch):
    import degradation.joule_mj1_wetted_domain_forward as module

    solid = SolidLithiumInventory(.08, .07, 1e-4, 2e-4, 1e-6, 2e-6)
    boundary = AccessibleDomainBoundary(
        .8, .25, DryoutBoundary(1, 1, 0, 10, .2, 0, 0, 1),
        SolidLithiumInventory(0, 0, 0, 0, 0, 0),
    )
    handoff = WettedDomainHandoff(1, .8, 10, 10, 1, solid)
    observed = {
        "physical_state_valid": True, "pore_volume_m3": (1, .9),
        "endpoint_values": {"electrolyte_lithium_mol": (10, 9.8), "particle_lithium_mol": (5, 5)},
        "loss_increments_mol": {
            "planar_sei_lithium_loss_mol": .2, "crack_sei_lithium_loss_mol": 0,
            "negative_lam_lithium_loss_mol": 0, "positive_lam_lithium_loss_mol": 0,
            "plating_lithium_loss_mol": 0,
        },
    }
    result = {"status": "completed", "continuation_solution": SimpleNamespace(cycles=[object()])}
    calls = []

    def run(**kwargs):
        calls.append(kwargs)
        return result

    runner = SimpleNamespace(
        handoff=handoff, amount_tolerance_mol=1e-9, volume_tolerance_m3=1e-12,
        parameter_values={"Ratio of lithium moles to SEI moles": 2, "SEI partial molar volume [m3.mol-1]": 1},
        run_m_cycle=run,
    )
    end_solid = replace(solid, planar_sei_mol=solid.planar_sei_mol + .2)
    monkeypatch.setattr(module, "extract_wetted_domain_observables", lambda *args, **kwargs: deepcopy(observed))
    monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *args, **kwargs: end_solid)
    return runner, boundary, observed, result, calls


def _run_coupled(case, **changes):
    runner, boundary, *_ = case
    kwargs = dict(
        cycle_number=101, starting_solution=object(), starting_state_provenance={"anchor": "explicit"},
        boundary=boundary, mechanical_lam_increment_mol=0, ec_partial_molar_volume_m3_mol=1,
    )
    kwargs.update(changes)
    return JouleMj1WettedDomainForward.run_coupled_m_cycle(runner, **kwargs)


def test_coupled_cycle_returns_only_accepted_mass_handoff(coupled_case):
    result = _run_coupled(coupled_case)
    assert result["status"] == "completed"
    assert result["accepted_for_continuation"] is True
    assert result["boundary_update"].accepted
    assert result["whole_cell_lithium_balance_residual_mol"] == pytest.approx(0, abs=1e-12)
    assert result["mechanical_lam_increment_mol"] == 0
    assert len(coupled_case[-1]) == 1


@pytest.mark.parametrize("gate,status", [
    ("solver", "cycle_solver_failed"),
    ("physical", "cycle_physical_state_rejected"),
    ("boundary", "cycle_boundary_rejected"),
    ("inventory", "whole_cell_lithium_balance_rejected"),
])
def test_coupled_cycle_rejects_each_gate_without_continuation(coupled_case, monkeypatch, gate, status):
    runner, _, observed, forward, _ = coupled_case
    if gate == "solver":
        forward["status"] = "failed"
    elif gate == "physical":
        observed["physical_state_valid"] = False
    elif gate == "boundary":
        observed["loss_increments_mol"]["planar_sei_lithium_loss_mol"] = -.2
    else:
        import degradation.joule_mj1_wetted_domain_forward as module
        bad_solid = replace(runner.handoff.target_solid_lithium, planar_sei_mol=.3)
        monkeypatch.setattr(module, "extract_wetted_solid_lithium", lambda *args, **kwargs: bad_solid)
    result = _run_coupled(coupled_case)
    assert result["status"] == status
    assert result["accepted_for_continuation"] is False
    assert "continuation_solution" not in result["forward"]
    assert "final_state" not in result["forward"]


@pytest.mark.parametrize("changes", [
    {"mechanical_lam_increment_mol": -1},
    {"mechanical_lam_increment_mol": float("nan")},
    {"ec_partial_molar_volume_m3_mol": 0},
])
def test_coupled_cycle_invalid_ledger_stops_before_solver(coupled_case, changes):
    with pytest.raises(ValueError):
        _run_coupled(coupled_case, **changes)
    assert not coupled_case[-1]


def test_coupled_cycle_boundary_must_match_mapped_handoff(coupled_case):
    boundary = replace(coupled_case[1], accessible_fraction=.7)
    with pytest.raises(ValueError, match="handoff"):
        _run_coupled(coupled_case, boundary=boundary)
    assert not coupled_case[-1]
