"""Scoped PyBaMM 26.4.3 spatial-average correctness backport.

Upstream issue #5810 and PR #5813 identify a dependency check that ignores
auxiliary domains and an invalid division simplification. This context applies
the two algebraic corrections in one sequential simulation process and restores
the backend on exit. It does not edit the installation, model parameters,
solver settings or any existing run. Keep the context active through model
construction, parameter processing and discretisation.
"""

from contextlib import contextmanager


def _is_independent_of(symbol, domain_matches):
    return not any(
        not node.children and any(
            domain_matches(domain)
            for domains in node.domains.values()
            for domain in domains
        )
        for node in symbol.pre_order()
    )


def _try_separable(cls, symbol, average_fn):
    import pybamm

    operator = type(symbol)
    if isinstance(symbol, (pybamm.Addition, pybamm.Subtraction)):
        left, right = symbol.orphans
        return operator(average_fn(left), average_fn(right))
    if isinstance(symbol, pybamm.Multiplication):
        left, right = symbol.orphans
        if cls.symbol_is_constant(left) or cls.symbol_is_constant(right):
            return operator(average_fn(left), average_fn(right))
    if isinstance(symbol, pybamm.Division):
        left, right = symbol.orphans
        if cls.symbol_is_constant(right):
            return operator(average_fn(left), average_fn(right))
    return None


@contextmanager
def corrected_spatial_averages():
    """Backport the verified upstream rules for one sequential PyBaMM scope."""
    import pybamm
    import pybamm.expression_tree.averages as averages

    if pybamm.__version__ != "26.4.3":
        raise ValueError("spatial-average backport is registered only for PyBaMM 26.4.3")
    old_dependency = averages._is_independent_of
    old_separable = averages._BaseAverage.__dict__["_try_separable"]
    averages._is_independent_of = _is_independent_of
    averages._BaseAverage._try_separable = classmethod(_try_separable)
    try:
        yield
    finally:
        averages._is_independent_of = old_dependency
        averages._BaseAverage._try_separable = old_separable
