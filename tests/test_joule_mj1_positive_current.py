"""Component checks for the experimental positive-current elimination.

These tests instantiate only PyBaMM submodels and symbolic expressions. They do
not construct a DFN, process parameters, discretise, integrate, or load saved
model states.
"""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pybamm
import pytest

from degradation import joule_mj1_positive_current as candidate


_DROP_NAME = "Total positive electrode interfacial current density variable [A.m-2]"


@pytest.fixture(autouse=True)
def component_only(monkeypatch):
    monkeypatch.setattr(
        pybamm.lithium_ion.DFN,
        "__init__",
        lambda *args, **kwargs: pytest.fail("component checks must not construct a DFN"),
    )


def _options(**overrides):
    options = {
        "SEI": ("interstitial-diffusion limited", "none"),
        "lithium plating": ("partially reversible", "none"),
        "SEI on cracks": ("true", "false"),
        "SEI film resistance": "distributed",
        "particle phases": ("2", "1"),
        "particle size": "single",
        "intercalation kinetics": "symmetric Butler-Volmer",
    }
    options.update(overrides)
    return pybamm.BatteryModelOptions(options)


def _symbolic_parameters():
    phase = SimpleNamespace(
        ne=pybamm.Scalar(1),
        R_sei=pybamm.Scalar(2),
        j0=lambda c_e, c_s, temperature: pybamm.InputParameter("j0"),
    )
    domain = SimpleNamespace(L=pybamm.Scalar(1), phase_params={"primary": phase})
    return SimpleNamespace(
        F=pybamm.Scalar(1),
        R=pybamm.Scalar(1),
        domain_params={"positive": domain},
    )


def _kinetics_inputs(*, include_auxiliary_state, zero_sei=False):
    variables = {
        "Positive electrode surface potential difference [V]": pybamm.InputParameter("phi_s_e"),
        "Positive electrode open-circuit potential [V]": pybamm.InputParameter("ocp_p"),
        "Positive electrolyte concentration [mol.m-3]": pybamm.InputParameter("c_e_p"),
        "Positive particle surface concentration [mol.m-3]": pybamm.InputParameter("c_s_p"),
        "Positive electrode temperature [K]": pybamm.InputParameter("T_p"),
        "Positive electrode interface utilisation": pybamm.InputParameter("u_p"),
        "Current collector current density [A.m-2]": pybamm.InputParameter("i_cc"),
        "X-averaged positive electrode surface area to volume ratio [m-1]": pybamm.Scalar(2),
        "Positive electrode surface area to volume ratio [m-1]": pybamm.Scalar(2),
    }
    if include_auxiliary_state:
        variables[_DROP_NAME] = pybamm.Variable(
            _DROP_NAME,
            domain="positive electrode",
            auxiliary_domains={"secondary": "current collector"},
        )
        variables["Positive SEI thickness [m]"] = pybamm.Scalar(0 if zero_sei else 1)
    return variables


def _entry(name, start, stop, *, scale=1.0, reference=0.0):
    return {
        "name": name,
        "slices": [{"start": start, "stop": stop, "step": None}],
        "scale": {"available": True, "value": scale},
        "reference": {"available": True, "value": reference},
    }


def _metadata(state_count, entries):
    return {
        "available": True,
        "state_count": state_count,
        "y_slices": entries,
        "y_slices_truncated": False,
    }


def _state_metadata_pair():
    source = _metadata(185, [
        _entry("negative physical state", 0, 60, scale=3.0, reference=-1.0),
        _entry("negative algebraic state", 60, 80, scale=0.5, reference=0.25),
        _entry(_DROP_NAME, 80, 85, scale=0.25, reference=0.0),
        _entry("positive physical state", 85, 140, scale=2.0, reference=1.0),
        _entry("positive algebraic state", 140, 185, scale=4.0, reference=-0.5),
    ])
    target = _metadata(180, [
        _entry("negative physical state", 0, 60, scale=3.0, reference=-1.0),
        _entry("negative algebraic state", 60, 80, scale=0.5, reference=0.25),
        _entry("positive physical state", 80, 135, scale=2.0, reference=1.0),
        _entry("positive algebraic state", 135, 180, scale=4.0, reference=-0.5),
    ])
    return source, target


def test_factory_scopes_film_and_auxiliary_state_to_a_cloned_positive_submodel():
    options = _options()
    negative_before = deepcopy(dict(options.negative))
    positive_before = deepcopy(dict(options.positive))

    submodel = candidate.make_positive_current_candidate(_symbolic_parameters(), options)

    assert isinstance(submodel, pybamm.interface.kinetics.SymmetricButlerVolmer)
    assert submodel.domain == "positive"
    assert submodel.reaction == "lithium-ion main"
    assert submodel.phase == "primary"
    assert submodel.options is not options
    assert submodel.options["SEI film resistance"] == "none"
    assert submodel.options["total interfacial current density as a state"] == "false"
    assert dict(options.negative) == negative_before
    assert dict(options.positive) == positive_before
    assert options["SEI film resistance"] == "distributed"
    assert options["total interfacial current density as a state"] == "true"
    assert submodel.get_fundamental_variables() == {}


@pytest.mark.parametrize("overrides", [
    {"SEI": ("interstitial-diffusion limited", "constant")},
    {"lithium plating": ("partially reversible", "irreversible")},
    {
        "SEI on cracks": ("true", "true"),
        "particle mechanics": ("swelling and cracking", "swelling and cracking"),
    },
    {"particle size": ("single", "distribution")},
    {"particle phases": ("2", "2")},
    {"intercalation kinetics": ("symmetric Butler-Volmer", "linear")},
])
def test_factory_rejects_options_outside_the_registered_scope(overrides):
    with pytest.raises(ValueError, match="positive-current candidate scope"):
        candidate.make_positive_current_candidate(_symbolic_parameters(), _options(**overrides))


def test_factory_rejects_unregistered_pybamm_version(monkeypatch):
    monkeypatch.setattr(candidate.pybamm, "__version__", "26.6.2")
    with pytest.raises(ValueError, match="26.4.3"):
        candidate.make_positive_current_candidate(_symbolic_parameters(), _options())


def test_candidate_current_is_old_positive_bv_expression_at_zero_sei_and_has_no_jtot_dependency():
    options = _options()
    param = _symbolic_parameters()
    old = pybamm.interface.kinetics.SymmetricButlerVolmer(
        param, "positive", "lithium-ion main", options, "primary"
    )
    reduced = candidate.make_positive_current_candidate(param, options)

    old_variables = {
        **_kinetics_inputs(include_auxiliary_state=True, zero_sei=True),
        **old.get_fundamental_variables(),
    }
    reduced_variables = _kinetics_inputs(include_auxiliary_state=False)
    old_outputs = old.get_coupled_variables(old_variables)
    reduced_outputs = reduced.get_coupled_variables(reduced_variables)

    main_key = "Positive electrode interfacial current density [A.m-2]"
    main_current = reduced_outputs[main_key]
    assert old_outputs[main_key].id == main_current.id
    assert reduced_outputs[_DROP_NAME].id == reduced_outputs[
        main_key
    ].id
    average_current = reduced_outputs[
        "X-averaged positive electrode interfacial current density [A.m-2]"
    ]
    assert reduced_outputs[
        "X-averaged total positive electrode interfacial current density variable [A.m-2]"
    ].id == average_current.id
    total_current_average_key = (
        "X-averaged positive electrode total interfacial current density [A.m-2]"
    )
    assert reduced_outputs[total_current_average_key].id == old_outputs[
        total_current_average_key
    ].id
    assert all(
        not isinstance(symbol, pybamm.Variable) or symbol.name != _DROP_NAME
        for symbol in main_current.pre_order()
    )


def test_model_replacement_changes_only_the_positive_primary_interface():
    options = _options()
    param = _symbolic_parameters()
    old_positive = pybamm.interface.kinetics.SymmetricButlerVolmer(
        param, "positive", "lithium-ion main", options, "primary"
    )
    negative = SimpleNamespace(options=options)
    model = SimpleNamespace(
        _built=False,
        is_discretised=False,
        options=options,
        param=param,
        submodels={
            "positive primary interface": old_positive,
            "negative primary interface": negative,
        },
    )

    replacement = candidate.replace_positive_current_submodel(model)

    assert replacement is model.submodels["positive primary interface"]
    assert replacement is not old_positive
    assert model.submodels["negative primary interface"] is negative
    assert negative.options is options
    assert negative.options["SEI film resistance"] == "distributed"
    assert replacement.param is param
    assert model.options is options
    assert options["SEI film resistance"] == "distributed"


@pytest.mark.parametrize("model_state", [
    {"_built": True, "is_discretised": False},
    {"_built": False, "is_discretised": True},
])
def test_model_replacement_rejects_built_or_discretised_model(model_state):
    options = _options()
    param = _symbolic_parameters()
    old_positive = pybamm.interface.kinetics.SymmetricButlerVolmer(
        param, "positive", "lithium-ion main", options, "primary"
    )
    model = SimpleNamespace(
        options=options,
        param=param,
        submodels={"positive primary interface": old_positive},
        **model_state,
    )

    with pytest.raises(ValueError, match="unbuilt, undiscretised"):
        candidate.replace_positive_current_submodel(model)


def test_state_projection_maps_all_other_states_and_reports_removed_indices():
    source, target = _state_metadata_pair()
    values = np.arange(185, dtype=np.float64)

    projected, metadata = candidate.project_positive_current_state(values, source, target)

    np.testing.assert_array_equal(projected, np.concatenate((values[:80], values[85:])))
    assert metadata["source_state_count"] == 185
    assert metadata["target_state_count"] == 180
    assert metadata["dropped_variable"] == _DROP_NAME
    assert metadata["dropped_width"] == 5
    assert metadata["dropped_source_indices"] == list(range(80, 85))
    assert metadata["mapped_variable_count"] == 4
    assert metadata["source_index_for_target"] == list(range(80)) + list(range(85, 185))


@pytest.mark.parametrize("mutation", ["scale", "reference", "width", "name", "extra_target"])
def test_state_projection_rejects_changes_beyond_the_one_auxiliary_group(mutation):
    source, target = _state_metadata_pair()
    target = deepcopy(target)
    entries = target["y_slices"]
    if mutation == "scale":
        entries[0]["scale"]["value"] = 4.0
    elif mutation == "reference":
        entries[0]["reference"]["value"] = 9.0
    elif mutation == "width":
        entries[1]["slices"][0]["stop"] -= 1
    elif mutation == "name":
        entries[0]["name"] = "renamed physical state"
    else:
        entries[3]["slices"][0]["stop"] = 179
        entries.append(_entry("new target state", 179, 180))

    with pytest.raises(ValueError):
        candidate.project_positive_current_state(np.arange(185, dtype=np.float64), source, target)


def test_state_projection_rejects_missing_drop_state_and_incomplete_metadata():
    source, target = _state_metadata_pair()
    without_drop = deepcopy(source)
    without_drop["y_slices"] = [
        {**entry, "name": "renamed current state"}
        if entry["name"] == _DROP_NAME else entry
        for entry in without_drop["y_slices"]
    ]
    with pytest.raises(ValueError, match="exactly one removable"):
        candidate.project_positive_current_state(np.arange(185), without_drop, target)

    truncated = deepcopy(source)
    truncated["y_slices_truncated"] = True
    with pytest.raises(ValueError, match="truncated"):
        candidate.project_positive_current_state(np.arange(185), truncated, target)


def test_state_projection_rejects_wrong_vector_length_and_target_retaining_removed_group():
    source, target = _state_metadata_pair()
    with pytest.raises(ValueError, match="source state_count"):
        candidate.project_positive_current_state(np.arange(184), source, target)

    retained = deepcopy(target)
    retained["y_slices"][3]["slices"][0]["stop"] = 175
    retained["y_slices"].append(_entry(_DROP_NAME, 175, 180))
    with pytest.raises(ValueError, match="must not contain"):
        candidate.project_positive_current_state(np.arange(185), source, retained)


def test_state_projection_checks_alias_indices_even_when_values_are_equal():
    source = _metadata(4, [
        _entry("a", 0, 1),
        _entry("alias of a", 0, 1),
        _entry("b", 1, 2),
        _entry("c", 2, 3),
        _entry(_DROP_NAME, 3, 4),
    ])
    target = _metadata(3, [
        _entry("a", 0, 1),
        _entry("alias of a", 0, 1),
        _entry("b", 1, 2),
        _entry("c", 2, 3),
    ])
    projected, _ = candidate.project_positive_current_state(np.zeros(4), source, target)
    np.testing.assert_array_equal(projected, np.zeros(3))

    # This changes the alias relationship while all current values stay zero.
    target["y_slices"][1]["slices"] = [{"start": 1, "stop": 2, "step": None}]
    target["y_slices"][2]["slices"] = [{"start": 0, "stop": 1, "step": None}]
    with pytest.raises(ValueError, match="source indices"):
        candidate.project_positive_current_state(np.zeros(4), source, target)
