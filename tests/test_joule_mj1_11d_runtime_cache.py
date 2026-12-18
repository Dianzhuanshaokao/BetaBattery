from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from data_processing.mj1_raw_qv import load_config
from identification_11d.dfn_11d_runtime_cache import (
    DFNRuntimeCache,
    INPUT_PARAMETER_NAMES,
    _instrument_solvers,
    input_values_from_physical_parameters,
    make_input_parameter_values,
    runtime_context_key,
    validate_runtime_inputs,
)
from identification_11d.startpoint_prior import decode_parameters
from identification_11d.startpoint_simulation import (
    FAST_FORWARD_OPT_IN_PRESETS,
    build_fast_opt_in_pilot,
    run_dfn,
)


ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs/sbi_0p1c_prior.json")
PILOT = {
    "output_period_s": 2,
    "solver": {
        "class": "CasadiSolver",
        "mode": "safe",
        "rtol": 0.001,
        "atol": 0.001,
        "return_solution_if_failed_early": False,
        "var_pts": {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20},
    },
}
THETA = np.array(
    [-13.0, -13.5, -5.0, -4.5, 1.2, 1.4, -3.0, 0.6, 0.58, 0.7, 0.2],
    dtype=float,
)


def _context_key(config=CONFIG, pilot=PILOT, *, parameters=None):
    import pybamm

    values = make_input_parameter_values(config, pybamm) if parameters is None else parameters
    return runtime_context_key(parameters=values, config=config, pilot=pilot, pybamm=pybamm)


def test_complete_input_vector_maps_all_11_decoded_coordinates_without_reordering():
    physical = decode_parameters(THETA, CONFIG)
    inputs = input_values_from_physical_parameters(physical)
    assert tuple(inputs) == INPUT_PARAMETER_NAMES
    np.testing.assert_array_equal(list(validate_runtime_inputs(inputs).values()), physical)
    with pytest.raises(ValueError, match="exactly the complete eleven"):
        validate_runtime_inputs({name: value for name, value in inputs.items() if name != INPUT_PARAMETER_NAMES[-1]})
    with pytest.raises(ValueError, match="exactly the complete eleven"):
        validate_runtime_inputs({**inputs, "unexpected": 1.0})
    bad = dict(inputs, **{INPUT_PARAMETER_NAMES[0]: np.nan})
    with pytest.raises(ValueError, match="finite scalar"):
        validate_runtime_inputs(bad)


def test_runtime_key_is_stable_and_covers_protocol_solver_and_fixed_parameters():
    baseline = _context_key()
    assert baseline == _context_key()

    changed_protocol = {**CONFIG, "protocol": {**CONFIG["protocol"], "temperature_k": 299.15}}
    assert baseline != _context_key(config=changed_protocol)

    changed_solver = {**PILOT, "solver": {**PILOT["solver"], "rtol": 0.002}}
    assert baseline != _context_key(pilot=changed_solver)

    import pybamm

    changed_parameters = make_input_parameter_values(CONFIG, pybamm)
    changed_parameters["Ambient temperature [K]"] = 299.15
    assert baseline != _context_key(parameters=changed_parameters)


def test_cache_reuses_one_context_replaces_after_success_and_keeps_old_on_failed_build():
    cache = DFNRuntimeCache()
    created = []

    first, hit = cache.acquire("a", lambda: created.append("a") or {"marker": "a"})
    assert hit is False
    same, hit = cache.acquire("a", lambda: pytest.fail("same context rebuilt"))
    assert hit is True and same is first

    with pytest.raises(RuntimeError, match="build failed"):
        cache.acquire("b", lambda: (_ for _ in ()).throw(RuntimeError("build failed")))
    assert cache.snapshot() == {"entries": 1, "hits": 1, "misses": 1, "evictions": 0}

    second, hit = cache.acquire("b", lambda: created.append("b") or {"marker": "b"})
    assert hit is False and second["marker"] == "b"
    assert created == ["a", "b"]
    assert cache.snapshot() == {"entries": 1, "hits": 1, "misses": 2, "evictions": 1}

    assert cache.discard("a", first) is False
    assert cache.discard("b", second) is True
    assert cache.snapshot()["entries"] == 0


def test_solver_timing_hook_accepts_simulation_before_experiment_models_exist():
    state = {}
    simulation = SimpleNamespace(steps_to_built_solvers=None, _built_experiment_solver=None)
    _instrument_solvers(simulation, state)
    assert state["instrumented_solver_ids"] == set()


def test_run_dfn_exposes_explicit_uncached_comparison_and_cache_control():
    signature = inspect.signature(run_dfn)
    assert signature.parameters["use_runtime_cache"].default is False
    assert signature.parameters["runtime_cache"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["timing"].kind is inspect.Parameter.KEYWORD_ONLY


def test_fast_opt_in_presets_only_change_solver_tolerance_and_output_period_explicitly():
    original = {**PILOT, "solver": {**PILOT["solver"], "var_pts": dict(PILOT["solver"]["var_pts"])}
                }
    frozen = {**original, "solver": {**original["solver"], "var_pts": dict(original["solver"]["var_pts"])}
              }

    solver_only = build_fast_opt_in_pilot(original, "idaklu_rtol1e-3_atol1e-3_period2s")
    assert solver_only["output_period_s"] == 2
    assert solver_only["solver"] == {
        "class": "IDAKLUSolver", "rtol": 1e-3, "atol": 1e-3,
        "var_pts": original["solver"]["var_pts"],
    }

    output_only = build_fast_opt_in_pilot(original, "casadi_safe_rtol1e-3_atol1e-3_period20s")
    assert output_only["output_period_s"] == 20
    assert output_only["solver"]["class"] == "CasadiSolver"
    assert output_only["solver"]["mode"] == "safe"
    assert output_only["solver"]["rtol"] == original["solver"]["rtol"]
    assert output_only["solver"]["atol"] == original["solver"]["atol"]
    assert output_only["solver"]["var_pts"] == original["solver"]["var_pts"]

    combined = build_fast_opt_in_pilot(original, "idaklu_rtol1e-3_atol1e-3_period20s")
    assert combined["output_period_s"] == 20
    assert combined["solver"]["class"] == "IDAKLUSolver"
    assert combined["solver"]["rtol"] == original["solver"]["rtol"]
    assert combined["solver"]["atol"] == original["solver"]["atol"]
    assert combined["solver"]["var_pts"] == original["solver"]["var_pts"]
    assert original == frozen
    assert FAST_FORWARD_OPT_IN_PRESETS["idaklu_rtol1e-5_atol1e-6_period20s"]["atol"] == 1e-6


def test_fast_opt_in_requires_the_frozen_safe_two_second_baseline():
    with pytest.raises(ValueError, match="frozen safe/2 s baseline"):
        build_fast_opt_in_pilot({**PILOT, "output_period_s": 20}, "idaklu_rtol1e-3_atol1e-3_period2s")
    changed_solver = {**PILOT, "solver": {**PILOT["solver"], "rtol": 1e-4}}
    with pytest.raises(ValueError, match="frozen safe/2 s baseline"):
        build_fast_opt_in_pilot(changed_solver, "idaklu_rtol1e-3_atol1e-3_period2s")
    with pytest.raises(ValueError, match="unknown opt-in forward preset"):
        build_fast_opt_in_pilot(PILOT, "invented_solver_fast")
