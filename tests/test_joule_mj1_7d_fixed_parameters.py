import numpy as np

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

