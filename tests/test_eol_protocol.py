import json
from pathlib import Path

import pytest

from degradation.eol_protocol import build_charge_steps, build_full_cycle_steps, validate_protocol_action
from lifecycle.contracts import LifecycleAction


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


@pytest.fixture
def config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_cccv_full_cycle_has_charge_cv_rest_discharge_rest(config):
    steps = build_full_cycle_steps("cccv", LifecycleAction(1.0, 1.0, 1.0, 1.0), config)

    assert steps == (
        "Charge at 1C until 4.2V",
        "Hold at 4.2V until 0.15A",
        "Rest for 30 minutes",
        "Discharge at 1C until 2.7V",
        "Rest for 30 minutes",
    )


def test_mscccv_full_cycle_has_four_soc_stages_and_voltage_continuation(config):
    steps = build_full_cycle_steps("mscccv", LifecycleAction(2.0, 1.5, 1.0, 0.5), config)

    assert steps == (
        "Charge at 2C for 0.100000 hours or until 4.2V",
        "Charge at 1.5C for 0.133333 hours or until 4.2V",
        "Charge at 1C for 0.200000 hours or until 4.2V",
        "Charge at 0.5C for 0.400000 hours or until 4.2V",
        "Charge at 0.5C until 4.2V",
        "Hold at 4.2V until 0.15A",
        "Rest for 30 minutes",
        "Discharge at 1C until 2.7V",
        "Rest for 30 minutes",
    )
    assert build_charge_steps("mscccv", LifecycleAction(2.0, 1.5, 1.0, 0.5), config) == steps[:6]


def test_cccv_requires_four_equal_rates_within_cccv_bounds(config):
    with pytest.raises(ValueError, match="four equal"):
        validate_protocol_action("cccv", LifecycleAction(1.0, 1.1, 1.0, 1.0), config)
    with pytest.raises(ValueError, match="CCCV rate"):
        validate_protocol_action("cccv", LifecycleAction(2.0, 2.0, 2.0, 2.0), config)


@pytest.mark.parametrize(
    "action",
    [LifecycleAction(0.49, 1.0, 1.0, 1.0), LifecycleAction(1.0, 2.51, 1.0, 1.0)],
)
def test_mscccv_rejects_actions_outside_canonical_bounds(config, action):
    with pytest.raises(ValueError, match="canonical bounds"):
        validate_protocol_action("mscccv", action, config)


def test_unknown_protocol_family_is_rejected(config):
    with pytest.raises(ValueError, match="Unsupported protocol family"):
        validate_protocol_action("pulse", LifecycleAction(1.0, 1.0, 1.0, 1.0), config)
