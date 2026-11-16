"""Restore final physical states and spatial metadata without changing arrays.

The Solution-level name cache contains final-state data for handoff only;
model expressions retain symbolic inputs for history diagnostics.
"""

from types import SimpleNamespace

import numpy as np


def cache_physical_state(solution) -> dict:
    """Expose saved final states by name for PyBaMM's cross-process handoff.

    Cloudpickle restores the state vector and source model, but PyBaMM's lazy
    processed-variable lookup can fail because its discretisation keys no
    longer match after deserialisation. The solver reads these physical state
    arrays when mapping the saved Solution into a freshly built step model.
    """
    import pybamm

    source_model = solution.all_models[-1]
    source_inputs = solution.all_inputs[-1]
    state = np.asarray(solution.all_ys[-1][:, -1], dtype=np.float64)
    if state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("saved final state vector is not finite and one dimensional")
    named: dict[str, np.ndarray] = {}
    for variable, slices in source_model.y_slices.items():
        if not isinstance(variable, pybamm.Variable):
            continue
        if len(slices) != 1:
            raise ValueError(f"saved state {variable.name!r} has multiple slices")
        raw = state[slices[0]]
        scale = np.asarray(variable.scale.evaluate(inputs=source_inputs), dtype=np.float64)
        reference = np.asarray(variable.reference.evaluate(inputs=source_inputs), dtype=np.float64)
        physical = np.asarray(reference + scale * raw, dtype=np.float64).reshape(-1)
        if physical.size != raw.size or not np.isfinite(physical).all():
            raise ValueError(f"saved state {variable.name!r} has invalid physical values")
        previous = named.get(variable.name)
        if previous is not None and not np.array_equal(previous, physical):
            raise ValueError(f"saved state name {variable.name!r} maps to different values")
        named[variable.name] = physical
    if not named:
        raise ValueError("saved state contains no named PyBaMM state variables")
    # A new concatenated Solution does not retain the instance-level cache.
    # Rebuild each saved model's physical state expressions from its own
    # slices so PyBaMM's large-scaled-state check can read the full history.
    cached_models = set()
    for model in solution.all_models:
        if id(model) in cached_models:
            continue
        cached_models.add(id(model))
        for variable, slices in model.y_slices.items():
            if not isinstance(variable, (pybamm.Variable, pybamm.ConcatenationVariable)):
                continue
            if len(slices) != 1:
                raise ValueError(f"saved state {variable.name!r} has multiple slices")
            expression = variable.reference + variable.scale * pybamm.StateVector(
                slices[0], domains=variable.domains
            )
            mesh = getattr(getattr(model.symbol_processor, "discretisation", None), "mesh", None)
            expression.mesh = mesh[variable.domain] if variable.domain else None
            for level in ("secondary", "tertiary"):
                domains = variable.domains[level]
                setattr(expression, f"{level}_mesh", mesh[domains] if domains else None)
            model._variables_processed[variable.name] = expression
            model._variables_casadi.pop(variable.name, None)
    final_solution = solution.last_state
    for target in (solution, final_solution):
        for name, values in named.items():
            target._variables[name] = SimpleNamespace(data=values)
    return {
        "kind": "physical_state_vector_name_cache",
        "state_variable_count": len(named),
        "source_model_name": source_model.name,
        "state_model_expression_cache_rebuilt": True,
        "source_model_count": len(cached_models),
        "scientific_state_modified": False,
    }
