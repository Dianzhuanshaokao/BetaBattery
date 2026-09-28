import json
from pathlib import Path

import pytest

from degradation.data_factory import apply_stage_a_calibrated_parameters


def test_li2025_prior_uses_table3_modes_and_published_scan_bounds():
    path = Path(__file__).resolve().parents[1] / "configs/mj1_li2025_7d_informative_prior.json"
    spec = json.loads(path.read_text())
    assert [item["name"] for item in spec] == [
        "sei_lithium_diffusivity",
        "inner_outer_sei_partial_molar_volume",
        "dead_lithium_decay_constant",
        "plating_rate_constant",
        "positive_lam_rate",
        "negative_lam_rate",
        "negative_cracking_rate_factor",
    ]
    assert all(item["prior_type"] == "triangular" for item in spec)
    assert spec[0]["bounds"] == [-20.0, -17.0]
    assert spec[0]["center"] == pytest.approx(-18.008423)
    assert spec[4]["bounds"] == [-18.0, -8.0]
    assert spec[6]["bounds"] == [-25.0, -20.0]


def test_stage_a_mapping_uses_lam_per_second_and_explicit_cracking_function():
    class Params:
        def __init__(self):
            self.updates = {}

        def update(self, values, check_already_exists=False):
            self.updates.update(values)

    params = Params()
    apply_stage_a_calibrated_parameters(
        params,
        {
            "positive_lam_rate": 2.98e-18,
            "negative_lam_rate": 2.84e-9,
            "negative_cracking_rate_factor": 5.29e-25,
        },
    )
    assert params.updates["Positive electrode LAM constant proportional term [s-1]"] == pytest.approx(2.98e-18)
    assert params.updates["Negative electrode LAM constant proportional term [s-1]"] == pytest.approx(2.84e-9)
    cracking = params.updates["Negative electrode cracking rate"]
    assert callable(cracking)
    assert cracking(298.15) == pytest.approx(5.29e-25)
