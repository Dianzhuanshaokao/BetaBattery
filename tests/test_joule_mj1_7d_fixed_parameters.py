import numpy as np
import pytest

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


def test_candidate_builder_accepts_keyword_only_source_audit_path(tmp_path):
    source_path = tmp_path / "li2025_7d_source_audit.json"

    with pytest.raises(TypeError):
        fixed_parameters.build_joule_mj1_7d_fixed_parameter_candidate(source_path)

    with pytest.raises(fixed_parameters.JouleMJ17DFixedParameterError, match="11D draw"):
        fixed_parameters.build_joule_mj1_7d_fixed_parameter_candidate(
            eleven_d_draw=object(),
            mechanistic_state=object(),
            reservoir_state=object(),
            seven_d_log10_values=(),
            seven_d_role="explicit_input",
            source_audit_path=source_path,
        )



import pybamm
from degradation.joule_mj1_7d_fixed_parameters import (
    EndpointFixedParameterCandidate,
    build_endpoint_fixed_parameter_candidate,
)


def _endpoint_source_parameters():
    from degradation.li2025_7d_parameters import load_li2025_7d_prior

    values = {
        "Ambient temperature [K]": 298.15,
        "Initial temperature [K]": 298.15,
        "Reference temperature [K]": 298.15,
        "Initial SEI thickness [m]": 4.867e-9,
        "Negative electrode thickness [m]": 85e-6,
        "Positive electrode thickness [m]": 72e-6,
        "Electrode height [m]": 0.1,
        "Electrode width [m]": 0.76,
        "Maximum concentration in negative electrode [mol.m-3]": 42102.0,
        "Maximum concentration in positive electrode [mol.m-3]": 50975.0,
        "Negative electrode porosity": 0.27,
        "Positive electrode porosity": 0.36,
        "Negative particle radius [m]": 7.5e-6,
        "Positive particle radius [m]": 3e-6,
    }
    for spec in load_li2025_7d_prior():
        for target in spec.targets:
            values[target] = 1.0
    values.update({
        "Dead lithium decay rate [s-1]": 1.0,
        "Exchange-current density for plating [A.m-2]": 1.0,
        "Exchange-current density for stripping [A.m-2]": 1.0,
    })
    for name in (
        "Negative electrode active material volume fraction",
        "Positive electrode active material volume fraction",
        "Initial concentration in negative electrode [mol.m-3]",
        "Initial concentration in positive electrode [mol.m-3]",
        "SEI resistivity [Ohm.m]",
        "Negative electrode diffusivity [m2.s-1]",
        "Positive electrode diffusivity [m2.s-1]",
        "Negative electrode exchange-current density [A.m-2]",
        "Positive electrode exchange-current density [A.m-2]",
        "Electrolyte diffusivity [m2.s-1]",
        "Electrolyte conductivity [S.m-1]",
    ):
        values[name] = 1.0
    return pybamm.ParameterValues(values)


@pytest.mark.parametrize(
    ("role", "expected_source", "expected_status", "expected_note"),
    [
        (
            "interval_posterior_mean",
            "explicit interval posterior mean",
            "interval_posterior_mean",
            "Fixed 7D coefficient inherited from the adjacent-RPT interval result.",
        ),
        (
            "posterior_validation_draw",
            "explicit interval posterior validation draw",
            "posterior_validation_draw",
            "Fixed 7D coefficient from the actual adjacent-RPT posterior validation draw; not an interval mean.",
        ),
    ],
)
def test_endpoint_parameter_builder_updates_only_11d_and_7d_and_preserves_lsei_ref(
    role, expected_source, expected_status, expected_note
):
    source = _endpoint_source_parameters()
    original = source.copy()
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=source,
        sampling_parameter_names=(
            "D_s_n [m2/s]", "D_s_p [m2/s]",
            "k_n [(A/m2)(mol/m3)^(-1.5)]", "k_p [(A/m2)(mol/m3)^(-1.5)]",
            "D_e", "sigma_e", "R_f [ohm*m^2]",
            "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
        ),
        physical_parameters_by_name={
            "D_s_n [m2/s]": 1e-13, "D_s_p [m2/s]": 2e-13,
            "k_n [(A/m2)(mol/m3)^(-1.5)]": 3e-6, "k_p [(A/m2)(mol/m3)^(-1.5)]": 4e-6,
            "D_e": 2.0, "sigma_e": 1.5, "R_f [ohm*m^2]": 1e-3,
            "eps_s_n": 0.6, "eps_s_p": 0.55,
            "theta_n_init": 0.7, "theta_p_init": 0.2,
        },
        seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
        seven_d_role=role,
        sei_reference_thickness_m=4.867e-9,
    )

    assert isinstance(candidate, EndpointFixedParameterCandidate)
    assert candidate.seven_d_role == role
    from degradation.li2025_7d_parameters import load_li2025_7d_prior

    first_target = load_li2025_7d_prior()[0].targets[0]
    provenance = candidate.parameter_provenance[first_target]
    assert provenance.source == expected_source
    assert provenance.status == expected_status
    assert provenance.note == expected_note
    assert candidate.sei_reference_thickness_m == pytest.approx(4.867e-9)
    assert candidate.parameter_values["Initial SEI thickness [m]"] == pytest.approx(4.867e-9)
    assert candidate.parameter_values["Negative electrode thickness [m]"] == pytest.approx(85e-6)
    assert candidate.parameter_values["Negative electrode active material volume fraction"] == pytest.approx(0.6)
    assert candidate.parameter_values["Positive electrode active material volume fraction"] == pytest.approx(0.55)
    assert candidate.parameter_values["Initial concentration in negative electrode [mol.m-3]"] == pytest.approx(
        42102.0 * 0.7
    )
    assert candidate.parameter_values["SEI resistivity [Ohm.m]"] == pytest.approx(1e-3 / 5e-9)
    assert original["Negative electrode active material volume fraction"] == pytest.approx(1.0)


def test_endpoint_parameter_builder_rejects_lsei_ref_change():
    with pytest.raises(ValueError, match="L_SEI|SEI thickness"):
        build_endpoint_fixed_parameter_candidate(
            source_parameter_values=_endpoint_source_parameters(),
            sampling_parameter_names=(
                "D_s_n [m2/s]", "D_s_p [m2/s]",
                "k_n [(A/m2)(mol/m3)^(-1.5)]", "k_p [(A/m2)(mol/m3)^(-1.5)]",
                "D_e", "sigma_e", "R_f [ohm*m^2]",
                "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
            ),
            physical_parameters_by_name={
                "D_s_n [m2/s]": 1e-13, "D_s_p [m2/s]": 2e-13,
                "k_n [(A/m2)(mol/m3)^(-1.5)]": 3e-6, "k_p [(A/m2)(mol/m3)^(-1.5)]": 4e-6,
                "D_e": 2.0, "sigma_e": 1.5, "R_f [ohm*m^2]": 1e-3,
                "eps_s_n": 0.6, "eps_s_p": 0.55,
                "theta_n_init": 0.7, "theta_p_init": 0.2,
            },
            seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
            seven_d_role="interval_posterior_mean",
            sei_reference_thickness_m=5.0e-9,
        )


def test_endpoint_parameter_builder_requires_all_eleven_registered_names():
    with pytest.raises(ValueError, match="eleven"):
        build_endpoint_fixed_parameter_candidate(
            source_parameter_values=_endpoint_source_parameters(),
            sampling_parameter_names=("D_s_n [m2/s]",),
            physical_parameters_by_name={"D_s_n [m2/s]": 1e-13},
            seven_d_log10_values=(-18.0, -4.2, -7.0, -10.0, -17.5, -8.5, -24.0),
            seven_d_role="interval_posterior_mean",
            sei_reference_thickness_m=4.867e-9,
        )
