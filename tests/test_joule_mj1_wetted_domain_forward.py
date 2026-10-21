"""Verify pore scope conversion without scaling Li amounts twice."""

from copy import deepcopy

import pytest

from degradation.joule_mj1_wetted_domain import SolidLithiumInventory
from degradation.joule_mj1_wetted_domain_forward import WettedDomainHandoff, scope_wetted_domain_observables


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
