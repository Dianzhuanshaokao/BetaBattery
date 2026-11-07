from pathlib import Path

import numpy as np
import pytest

from calibration.sbi_0p1c_observation import encode_qv, load_config
from calibration.sbi_0p1c_prior import decode_parameters


CONFIG = Path(__file__).resolve().parents[1] / "configs/internal/sbi_0p1c.json"


def test_full_qv_keeps_absolute_capacity_scale_and_unclipped_voltage():
    observation = encode_qv([0.0, 1.0, 2.0, 3.0], [4.202133, 3.8, 3.3, 2.4985], load_config(CONFIG))
    assert observation.shape == (100, 2)
    assert observation.dtype == np.float32
    assert observation[0, 0] == 0
    assert observation[-1, 0] == pytest.approx(3.0 / 3.5)
    assert observation[0, 1] > 1
    assert observation[-1, 1] < 0


@pytest.mark.parametrize("q", ([0.1, 1.0, 2.0], [0.0, 2.0, 0.0], [0.0, 1.0, 1.0]))
def test_incomplete_reset_or_duplicate_capacity_is_not_repaired(q):
    with pytest.raises(ValueError):
        encode_qv(q, [4.2, 3.5, 2.5], load_config(CONFIG))


def test_new_author_prior_does_not_copy_or_modify_the_old_pickle_support():
    config = load_config(CONFIG)
    prior = config["prior"]["parameters"]
    assert len(prior) == 11
    assert prior[9]["low"] == 0.473
    assert prior[10]["low"] == 0.0
    center = np.array([(p["low"] + p["high"]) / 2 for p in prior])
    decoded = decode_parameters(center, config)
    assert decoded[0] == pytest.approx(1e-13)
    assert decoded[7] == pytest.approx(0.65)
    assert config["compute_budget"]["approved"] is False
    with pytest.raises(ValueError, match="prior"):
        center[10] = -0.01
        decode_parameters(center, config)
