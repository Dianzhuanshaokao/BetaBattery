"""Arithmetic/AD checks only: no DFN, solver or default OCP replacement."""

import ast
from fractions import Fraction
import inspect
from types import SimpleNamespace

import casadi
import mpmath as mp
import numpy as np
import pybamm
import pytest

from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1, get_base_params_mj1
from degradation import joule_mj1_ocp_expression as candidate


SAVED_STO = np.array([
    0.3191147539634491, 0.3275320518581188, 0.3461228202798769,
    0.37791929610906827, 0.4120450966808554,
])


@pytest.fixture(autouse=True)
def forbid_models_and_solvers(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("OCP arithmetic checks must not construct a model or solver")
    monkeypatch.setattr(pybamm.lithium_ion.DFN, "__init__", forbidden)
    monkeypatch.setattr(pybamm.Simulation, "__init__", forbidden)
    monkeypatch.setattr(pybamm.BaseSolver, "__init__", forbidden)


def _oracle():
    """Execute the registered source with exact binary constants at high precision."""
    class BinaryConstants(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, float):
                return ast.copy_location(ast.Call(
                    func=ast.Name(id="mp_float", ctx=ast.Load()),
                    args=[node], keywords=[],
                ), node)
            return node

    tree = ast.fix_missing_locations(BinaryConstants().visit(
        ast.parse(inspect.getsource(anode_ocp_mj1)),
    ))
    namespace = {
        "mp_float": mp.mpf,
        "pybamm": SimpleNamespace(exp=mp.exp, tanh=mp.tanh, arctan=mp.atan),
    }
    exec(compile(tree, "<registered_ocp_high_precision>", "exec"), namespace)
    return namespace["anode_ocp_mj1"]


def _backends(expression, x):
    expressions = [expression, expression.diff(x), expression.diff(x).diff(x)]
    z = casadi.MX.sym("sto")
    fun = casadi.Function("ocp_arithmetic", [z], [
        expr.to_casadi(inputs={x.name: z}) for expr in expressions
    ])
    value = expression.to_casadi(inputs={x.name: z})
    slope = casadi.jacobian(value, z)
    native_ad = casadi.Function("ocp_casadi_ad", [z], [value, slope, casadi.jacobian(slope, z)])

    def evaluate(value):
        symbol = np.array([np.asarray(expr.evaluate(inputs={x.name: value})).item()
                           for expr in expressions])
        converted = np.array([np.asarray(item).item() for item in fun(value)])
        direct_ad = np.array([np.asarray(item).item() for item in native_ad(value)])
        return symbol, converted, direct_ad

    return evaluate


def test_exact_constant_and_default_binding_are_unchanged():
    c = candidate._COEFFICIENTS
    exact = sum((Fraction(c[name]) * sign for name, sign in (
        ("a3", 1), ("b1", -1), ("c1", 1), ("e1", -1),
        ("f1", -1), ("g1", -1), ("h1", -1),
    )), Fraction())
    assert Fraction(candidate._CONSTANT) == exact
    assert candidate._CONSTANT.hex() == "0x1.628e1cb8c78d0p-4"
    assert get_base_params_mj1()["Negative electrode OCP [V]"] is anode_ocp_mj1


@pytest.mark.parametrize("side", [0, 1])
def test_normalised_remainders_match_value_and_two_derivatives_at_zero_and_tails(side):
    x = pybamm.InputParameter("x")
    evaluate = _backends(candidate._tanh_remainders(x)[side], x)
    for value in [-1000., -20., -1., -1e-15, 0., 1e-15, 1., 20., 1000.]:
        symbol, converted, direct_ad = evaluate(value)
        with mp.workdps(100):
            v = mp.mpf(value)
            # Use stable high-precision exponentials even in saturated tails.
            q = mp.exp(-2 * abs(v))
            plus = 2 * (q if v < 0 else 1) / (1 + q)
            minus = -2 * (1 if v < 0 else q) / (1 + q)
            slope = 4*q/(1+q)**2
            curvature = -2*mp.tanh(v)*slope
            expected = np.array([float((plus, minus)[side]), float(slope), float(curvature)])
        # A near-zero curvature needs an absolute roundoff bound as well.
        np.testing.assert_allclose(symbol, expected, rtol=3e-14, atol=32*np.finfo(float).eps)
        np.testing.assert_allclose(converted, expected, rtol=3e-14, atol=32*np.finfo(float).eps)
        np.testing.assert_allclose(direct_ad, expected, rtol=3e-14, atol=32*np.finfo(float).eps)


def test_full_expression_and_ad_against_registered_real_function():
    x = pybamm.InputParameter("sto")
    evaluate = _backends(candidate.anode_ocp_mj1_stable(x), x)
    c = candidate._COEFFICIENTS
    centres = [-c[name + "3"] for name in "bcefgh"]
    points = np.unique(np.concatenate((
        np.linspace(0., 1., 101), SAVED_STO,
        [-1000., -10., -3., -2., -1., 2., 10., 40.], centres,
        np.nextafter(centres, -np.inf), np.nextafter(centres, np.inf),
    )))
    with mp.workdps(100):
        oracle = _oracle()
        for value in points:
            derivatives = np.array([float(mp.diff(oracle, mp.mpf(float(value)), order))
                                    for order in range(4)])
            expected = derivatives[:3]
            symbol, converted, direct_ad = evaluate(float(value))
            assert np.isfinite([symbol, converted, direct_ad]).all()
            # PyBaMM can distribute a*(sto+b) to a*sto+a*b. Near the steep
            # h transition, an ULP-sized phase change is magnified in d2 by
            # d3. Include that conditioning explicitly; no DFN threshold.
            phase_roundoff = 8*np.spacing(max(1., abs(value))) * abs(derivatives[1:])
            allowance = 3e-11*abs(expected) + 3e-10 + phase_roundoff
            for actual in (symbol, converted, direct_ad):
                assert np.all(abs(actual - expected) <= allowance), (value, actual, expected)


def test_saved_nodes_reduce_maximum_value_error_without_claiming_grid_dominance():
    x = pybamm.InputParameter("sto")
    old = _backends(anode_ocp_mj1(x), x)
    new = _backends(candidate.anode_ocp_mj1_stable(x), x)
    old_errors, new_errors = [], []
    with mp.workdps(100):
        oracle = _oracle()
        for value in SAVED_STO:
            expected = oracle(mp.mpf(float(value)))
            old_errors.append(abs(mp.mpf(old(float(value))[1][0]) - expected))
            new_errors.append(abs(mp.mpf(new(float(value))[1][0]) - expected))
    assert max(new_errors) < max(old_errors)


def test_vector_and_parameter_function_paths_use_same_candidate():
    values = np.linspace(0., 1., 7)
    expression = candidate.anode_ocp_mj1_stable(pybamm.Vector(values))
    expected = np.array([candidate.anode_ocp_mj1_stable(pybamm.Scalar(v)).evaluate()
                         for v in values]).reshape(-1)
    np.testing.assert_allclose(expression.evaluate().reshape(-1), expected, rtol=1e-12, atol=1e-12)
    parameter = pybamm.FunctionParameter("candidate OCP", {"sto": pybamm.InputParameter("sto")})
    processed = pybamm.ParameterValues({"candidate OCP": candidate.anode_ocp_mj1_stable}).process_symbol(parameter)
    assert np.asarray(processed.evaluate(inputs={"sto": .35})).item() == pytest.approx(
        candidate.anode_ocp_mj1_stable(pybamm.InputParameter("sto")).evaluate(inputs={"sto": .35}), abs=1e-15,
    )


def test_remainder_extreme_finite_arguments_have_finite_outputs_and_ad():
    x = pybamm.InputParameter("x")
    for side, saturation in ((0, (0., 2.)), (1, (-2., 0.))):
        evaluate = _backends(candidate._tanh_remainders(x)[side], x)
        for value, expected in zip((-np.finfo(float).max, np.finfo(float).max), saturation):
            # x-abs(x) can overflow toward -inf; exp(-inf)=0 remains defined.
            with np.errstate(over="ignore", under="ignore"):
                results = evaluate(value)
            for result in results:
                np.testing.assert_array_equal(result, [expected, 0., 0.])
