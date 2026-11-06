"""Registered IDAKLU solver factory retained by the mainline 7D forward."""

from __future__ import annotations

import json
from importlib import metadata

IDAKLU_VERSIONS = {"pybamm": "26.4.3", "pybammsolvers": "0.6.0"}
IDAKLU_METHOD_DIFFERENCES = [
    "IDA adaptive stepping differs from Casadi safe global-window halving and postprocessed event localization.",
    "calc_ic=true computes consistent initial state/derivative; the physical state mapping is retained but numerical initialization differs.",
    "Native IDA event root return differs from Casadi event localization.",
    "With period=None, adaptive output sampling follows different t_eval/t_interp branches and returned samples may differ.",
    "The Casadi max_step_decrease_count=5 is a reference-only setting with no IDAKLU equivalent.",
]


def _strict_json_equal(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return (
            actual.keys() == expected.keys()
            and all(_strict_json_equal(actual[key], value) for key, value in expected.items())
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _strict_json_equal(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return actual == expected


def runtime_versions() -> dict:
    return {
        "pybamm": metadata.version("pybamm"),
        "pybammsolvers": metadata.version("pybammsolvers"),
    }


def validate_runtime_versions(versions) -> None:
    if not _strict_json_equal(versions, IDAKLU_VERSIONS):
        raise ValueError(f"IDAKLU runtime versions differ from the registered contract: {versions}")


def make_solver(pybamm, config, base, versions=None):
    """Build the registered IDAKLU solver and its provenance record."""
    if versions is None:
        raise ValueError("IDAKLU comparison requires a prevalidated runtime version record")
    validate_runtime_versions(versions)
    reference_solver = base.get("solver")
    if (
        not isinstance(reference_solver, dict)
        or reference_solver.get("kind") != "CasadiSolver"
        or reference_solver.get("mode") != "safe"
    ):
        raise ValueError("IDAKLU comparison requires the SHA-bound Casadi safe base solver")
    solver_contract = config["effective_solver"]
    solver = pybamm.IDAKLUSolver(rtol=reference_solver["rtol"], atol=reference_solver["atol"])
    if type(solver).__name__ != "IDAKLUSolver":
        raise TypeError("IDAKLU constructor returned an unexpected solver class")
    effective_options = json.loads(json.dumps(solver.options, allow_nan=False))
    if not _strict_json_equal(effective_options, solver_contract["effective_options"]):
        raise ValueError("installed IDAKLU effective options differ from the frozen JSON contract")
    if (
        type(solver.rtol) not in (float, int)
        or solver.rtol != reference_solver["rtol"]
        or type(solver.atol) not in (float, int)
        or solver.atol != reference_solver["atol"]
    ):
        raise ValueError("IDAKLU constructor changed the SHA-bound base tolerances")
    root_method_class = type(solver.root_method).__name__
    casadi_reference = dict(reference_solver)
    casadi_reference["max_step_decrease_count_reference_only"] = config[
        "reference_casadi_max_step_decrease_count"
    ]
    provenance = {
        "kind": "IDAKLUSolver",
        "rtol": float(solver.rtol),
        "atol": float(solver.atol),
        "effective_options": effective_options,
        "root_method_class": root_method_class,
        "root_tol": float(solver.root_tol),
        "versions": versions,
        "reference_casadi_solver": casadi_reference,
        "method_differences": IDAKLU_METHOD_DIFFERENCES,
        "casadi_max_step_decrease_count_applied": False,
    }
    return solver, provenance
