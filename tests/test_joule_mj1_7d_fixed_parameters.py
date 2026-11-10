import numpy as np

import degradation.joule_mj1_7d_fixed_parameters as fixed_parameters
from degradation.joule_mj1_7d_fixed_parameters import _load_seven_d_vector


def test_fixed_candidate_builder_accepts_actual_posterior_validation_draw_role():
    vector = np.asarray(
        [-17.069887161254883, -4.484901428222656, -6.84749698638916,
         -10.369671821594238, -16.238683700561523, -9.564725875854492,
         -23.807491302490234],
        dtype=np.float64,
    )

    decoded, physical, specs = _load_seven_d_vector(
        vector, "posterior_validation_draw"
    )

    assert np.array_equal(decoded, vector)
    assert tuple(physical) == tuple(spec.name for spec in specs)
    assert len(physical) == 7


def test_source_audit_can_be_loaded_from_an_explicit_results_root(monkeypatch, tmp_path):
    expected = {"frozen_25c_context": {"sei_growth_activation_energy_j_per_mol": 1.0}}
    observed = []

    def load_json(path, label):
        observed.append((path, label))
        return expected

    monkeypatch.setattr(fixed_parameters, "_load_json", load_json)
    source_path = tmp_path / "li2025_7d_source_audit.json"

    context = fixed_parameters._load_source_audit_context(source_path)

    assert observed == [(source_path, "Li2025 7D source audit")]
    assert context == expected["frozen_25c_context"]

