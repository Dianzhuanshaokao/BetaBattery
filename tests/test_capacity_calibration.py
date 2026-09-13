import json
from pathlib import Path

import pytest

from degradation.capacity_calibration import calibrate_effective_width
from degradation.eol_backend import gate2b_parameter_updates
from degradation.eol_inventory import build_primary_inventory


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


def test_effective_width_bisection_reaches_capacity_target():
    result = calibrate_effective_width(
        capacity_fn=lambda width_m: 30.0 * width_m,
        target_ah=0.74,
        bounds_m=(0.02, 0.03),
        relative_tolerance=1.0e-5,
        max_iterations=20,
    )

    assert result.effective_electrode_width_m == pytest.approx(0.74 / 30.0, rel=1.0e-5)
    assert result.capacity_ah == pytest.approx(0.74, rel=1.0e-5)
    assert result.relative_error <= 1.0e-5


def test_effective_width_calibration_rejects_unbracketed_target():
    with pytest.raises(ValueError, match="not bracketed"):
        calibrate_effective_width(
            capacity_fn=lambda width_m: 10.0 * width_m,
            target_ah=0.74,
            bounds_m=(0.02, 0.03),
            relative_tolerance=0.01,
        )


def test_effective_width_calibration_fails_when_iteration_budget_misses_tolerance():
    with pytest.raises(RuntimeError, match="did not reach"):
        calibrate_effective_width(
            capacity_fn=lambda width_m: 30.0 * width_m,
            target_ah=0.74,
            bounds_m=(0.02, 0.03),
            relative_tolerance=1.0e-8,
            max_iterations=1,
        )


def test_backend_uses_one_frozen_effective_width_across_all_strata():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    config["effective_electrode_width_m"] = 0.0245
    specs = build_primary_inventory(config)

    for spec in (specs[0], specs[1000], specs[2000], specs[5000]):
        updates = gate2b_parameter_updates(spec, config)
        assert updates["Electrode width [m]"] == 0.0245
        assert updates["Ambient temperature [K]"] == spec.ambient_temperature_k
