"""Experimental arithmetic candidate for the registered MJ1 negative OCP.

This module is not bound into any forward model or parameter default. It reads
the coefficients from the authoritative specification without modifying it.
The real function is unchanged; floating point values and AD can differ.
"""

import ast
from fractions import Fraction
import inspect

import pybamm

from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1


def _registered_coefficients():
    """Read literal coefficient assignments, without executing source code."""
    function = ast.parse(inspect.getsource(anode_ocp_mj1)).body[0]
    result = {}
    for node in function.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Tuple)):
            names = [item.id for item in node.targets[0].elts]
            values = ast.literal_eval(node.value)
            result.update(zip(names, values, strict=True))
    return result


_COEFFICIENTS = _registered_coefficients()
_EXACT_CONSTANT = sum((Fraction(_COEFFICIENTS[name]) * sign for name, sign in (
    ("a3", 1), ("b1", -1), ("c1", 1), ("e1", -1),
    ("f1", -1), ("g1", -1), ("h1", -1),
)), Fraction())
_CONSTANT = float(_EXACT_CONSTANT)
if Fraction(_CONSTANT) != _EXACT_CONSTANT:
    raise ValueError("registered OCP constant sum is no longer exactly float64 representable")


def _tanh_remainders(x):
    """Return (1+tanh(x), tanh(x)-1) using bounded exponential arguments.

    Both terms share exp(-abs(x)). It cancels exactly over the reals, including
    in the first/second quotient derivatives at zero. No sign selector, state
    clipping or exponent with a positive argument is introduced. Saturated
    tails can underflow to zero, as in the original tanh implementation.
    """
    magnitude = abs(x)
    positive = pybamm.exp(x - magnitude)
    negative = pybamm.exp(-x - magnitude)
    denominator = positive + negative
    return 2 * positive / denominator, -2 * negative / denominator


def anode_ocp_mj1_stable(sto):
    """Same-real-function candidate; not a production OCP replacement.

    The original exponential and polynomial terms retain their overflow
    limits. This does not qualify unknown Newton states or repair a solver.
    """
    c = _COEFFICIENTS
    value = (
        c["a1"] * pybamm.exp(c["a2"] * sto) + _CONSTANT
        + c["a4"] * pybamm.exp(c["a5"] * sto)
        + c["a6"] * (sto - 0.55)**2
        + c["a7"] * pybamm.exp(c["a8"] * sto)
        + c["h4"] * pybamm.arctan(c["h5"] * (sto + c["h6"]))
    )
    # The unshifted d term also uses bounded exponentials: differentiating
    # PyBaMM's tanh twice introduces cosh/sinh overflow in saturated tails.
    d_plus, d_minus = _tanh_remainders(c["d2"] * (sto + c["d3"]))
    value = value + c["d1"] * (d_plus + d_minus) / 2
    for name in "bcefgh":
        plus, minus = _tanh_remainders(c[name + "2"] * (sto + c[name + "3"]))
        value = value + c[name + "1"] * (minus if name == "c" else plus)
    return value
