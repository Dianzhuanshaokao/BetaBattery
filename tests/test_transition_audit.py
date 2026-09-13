import numpy as np
import pytest

from degradation.transition_audit import audit_transition_arrays


def _valid_data(n=4):
    return {
        "states": np.zeros((n, 10), dtype=np.float32),
        "actions": np.array(
            [[0.5 + 0.1 * i, 0.6 + 0.1 * i, 0.7 + 0.05 * i, 0.4 + 0.02 * i] for i in range(n)],
            dtype=np.float32,
        ),
        "next_states": np.ones((n, 10), dtype=np.float32),
        "diagnostics": np.array([[1.0 + i * 0.1, 300.0 + i, 4.1] for i in range(n)], dtype=np.float32),
        "risks": np.array([[0.01, 0.05 + i * 0.02, 0.01] for i in range(n)], dtype=np.float32),
        "priv_obs": np.array([[0.01 - i * 0.01, 1e-9, 12000.0, 22000.0, 0.02, 1.0 + i] for i in range(n)], dtype=np.float32),
    }


def test_transition_audit_accepts_finite_varied_pilot_data():
    report = audit_transition_arrays(_valid_data())
    assert report["sample_count"] == 4
    assert report["action_dim"] == 4
    assert report["eta_plating_unique_count"] == 4


def test_transition_audit_rejects_constant_plating_channel():
    data = _valid_data()
    data["priv_obs"][:, 0] = 0.05
    with pytest.raises(ValueError, match="eta_plating"):
        audit_transition_arrays(data)


def test_transition_audit_rejects_nonfinite_values():
    data = _valid_data()
    data["diagnostics"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        audit_transition_arrays(data)


def test_transition_audit_rejects_actions_outside_canonical_bounds():
    data = _valid_data()
    data["actions"][0, 0] = 3.5
    with pytest.raises(ValueError, match="action bounds"):
        audit_transition_arrays(data)
