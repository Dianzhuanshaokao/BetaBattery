"""Bounded equation evaluation on one captured PyBaMM native state row."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import math
import numbers
from typing import Any

import numpy as np

from degradation.joule_mj1_idaklu_diagnostic import _model


_VERSION = "26.4.3"
_SCHEMA = "joule_mj1_failure_equations_audit.v1"
_MAX_STATES, _MAX_VARIABLES = 512, 32
PRECISION_VARIABLE_NAMES = (
    "Negative particle surface concentration [mol.m-3]",
    "Negative particle surface stoichiometry",
    "Negative electrode open-circuit potential [V]",
)
_PRECISION_SOURCE_PATH = "configs/cell_specs/lg_mj1_spec.py"
_PRECISION_SOURCE_SHA256 = "4050711abdc0eb02070724551bfe65c72e0468b01c6e60bd84386a21ece49e4e"


def _finite(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ValueError("expected a finite real number")
    return float(value)


def _metadata(info: Any, label: str, state_count: int) -> list[dict[str, Any]]:
    if (not isinstance(info, Mapping) or "state_count_error" in info or "y_slices_error" in info
            or info.get("available") is not True):
        raise ValueError(f"{label} model metadata is unavailable or incomplete")
    if info.get("y_slices_truncated") is not False:
        raise ValueError(f"{label} y_slices are truncated")
    entries = info.get("y_slices")
    if not isinstance(entries, list) or len(entries) > 64:
        raise ValueError(f"{label} y_slices are unavailable or over the bound")
    for entry in entries:
        if (not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str)
                or any(k in entry for k in ("slices_error", "slices_truncated"))):
            raise ValueError(f"{label} y_slices contain errors or truncation")
        if any(not isinstance(entry.get(k), Mapping) or "error" in entry[k]
               for k in ("scale", "reference")):
            raise ValueError(f"{label} y_slices contain invalid scale/reference metadata")
        parts = entry.get("slices")
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"{label} y_slices contain an empty slice list")
        for part in parts:
            if not isinstance(part, Mapping):
                raise ValueError(f"{label} y_slices contain an invalid slice")
            start, stop, step = part.get("start"), part.get("stop"), part.get("step")
            if (isinstance(start, bool) or not isinstance(start, numbers.Integral)
                    or isinstance(stop, bool) or not isinstance(stop, numbers.Integral)
                    or int(start) < 0 or int(stop) < int(start) or int(stop) > state_count
                    or step not in (None, 1)):
                raise ValueError(f"{label} y_slices contain an invalid range")
    return entries


def _array(value: Any, label: str, *, vector: bool = False) -> np.ndarray:
    array = np.asarray(value)
    if array.size > _MAX_STATES:
        raise ValueError(f"{label} exceeds the state bound")
    if array.dtype.kind not in {"f", "i", "u"} or array.dtype.itemsize > 8:
        raise ValueError(f"{label} is not a supported numeric array")
    if vector and (array.ndim > 2 or (array.ndim == 2 and 1 not in array.shape)):
        raise ValueError(f"{label} is not a vector")
    return np.asarray(array, dtype=np.float64).reshape(-1).copy()


def _stats(values: np.ndarray, include_values: bool = True) -> dict[str, Any]:
    finite = np.isfinite(values)
    selected = values[finite]
    out = {"size": int(values.size), "finite_count": int(selected.size),
           "nonfinite_count": int(values.size - selected.size)}
    out.update({"minimum": float(np.min(selected)), "maximum": float(np.max(selected)),
                "max_abs": float(np.max(np.abs(selected)))} if selected.size else
               {"minimum": None, "maximum": None, "max_abs": None})
    if include_values:
        out["values"] = [float(x) if ok else None for x, ok in zip(values, finite, strict=True)]
    return out


def _unavailable(reason: str, **details: Any) -> dict[str, Any]:
    return {"available": False, "reason": reason, **details}


def _reported_values(report: Mapping[str, Any], label: str) -> np.ndarray:
    values = report.get("values")
    if not isinstance(values, list):
        raise ValueError(f"{label} report has no numeric values")
    try:
        return np.asarray([
            np.nan if value is None else _finite(value)
            for value in values
        ], dtype=np.float64)
    except ValueError as error:
        raise ValueError(f"{label} report contains unsupported values") from error


def _reference_variable(report: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    variables = report.get("variables")
    if not isinstance(variables, list):
        return None
    return next((item for item in variables
                 if isinstance(item, Mapping) and item.get("name") == name), None)


def _equal_numeric_arrays(left: Any, right: Any) -> bool:
    try:
        left_values = _reported_values({"values": left}, "left reference")
        right_values = _reported_values({"values": right}, "right reference")
    except ValueError:
        return False
    return (left_values.shape == right_values.shape
            and bool(np.isfinite(left_values).all() and np.isfinite(right_values).all())
            and bool(np.array_equal(left_values, right_values)))


def _equal_reported_variable(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    return (left.get("shape") == right.get("shape")
            and _equal_numeric_arrays(left.get("values"), right.get("values")))


def _reference_comparison(
    symbol_report: Mapping[str, Any], reference: Mapping[str, Any],
) -> dict[str, Any]:
    checks = {
        "schema": reference.get("schema") == _SCHEMA,
        "status": reference.get("status") == "equations_evaluated",
        "pybamm_version": reference.get("pybamm_version") == _VERSION,
        "native_returned_time_s": reference.get("native_returned_time_s") == symbol_report.get(
            "native_returned_time_s"
        ),
        "state_count": reference.get("state_count") == symbol_report.get("state_count"),
        "inputs": reference.get("inputs") == symbol_report.get("inputs"),
        "rhs_values": _equal_numeric_arrays(
            reference.get("rhs", {}).get("values") if isinstance(reference.get("rhs"), Mapping) else None,
            symbol_report.get("rhs", {}).get("values") if isinstance(symbol_report.get("rhs"), Mapping) else None,
        ),
        "algebraic_values": _equal_numeric_arrays(
            reference.get("algebraic", {}).get("values") if isinstance(reference.get("algebraic"), Mapping) else None,
            symbol_report.get("algebraic", {}).get("values") if isinstance(symbol_report.get("algebraic"), Mapping) else None,
        ),
    }
    reference_surface = _reference_variable(
        reference, "Negative particle surface concentration [mol.m-3]"
    )
    symbol_surface = _reference_variable(
        symbol_report, "Negative particle surface concentration [mol.m-3]"
    )
    checks["negative_surface_concentration_values"] = bool(
        reference_surface is not None and symbol_surface is not None
        and _equal_reported_variable(reference_surface, symbol_surface)
    )
    return {
        "reference_job": "39153",
        "checks": checks,
        "matched": all(checks.values()),
        "mismatched_checks": [name for name, matched in checks.items() if not matched],
    }


def _precision_reference_nodes(reference: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[dict[str, Any]]]:
    check = reference.get("scalar_expression_check")
    if not isinstance(check, Mapping):
        check = reference
    if check.get("kind") != "registered_ocp_scalar_expression_precision_check":
        raise ValueError("scalar precision reference has an unsupported kind")
    if (check.get("source_path") != _PRECISION_SOURCE_PATH
            or check.get("source_sha256") != _PRECISION_SOURCE_SHA256):
        raise ValueError("scalar precision reference is not bound to the registered MJ1 OCP source")
    nodes = check.get("base_nodes")
    if not isinstance(nodes, list) or len(nodes) != 5:
        raise ValueError("scalar precision reference must contain the five registered base nodes")
    validated = []
    for index, node in enumerate(nodes):
        if not isinstance(node, Mapping) or node.get("node_index") != index:
            raise ValueError("scalar precision reference nodes must be indexed in registered order")
        sto = _finite(node.get("sto"))
        try:
            oracle = Decimal(str(node.get("oracle_binary_coefficients_v")))
        except (InvalidOperation, ValueError) as error:
            raise ValueError("scalar precision reference contains an invalid high-precision OCP value") from error
        if not oracle.is_finite():
            raise ValueError("scalar precision reference contains a non-finite high-precision OCP value")
        scalar_casadi = _finite(node.get("casadi_scalar_v"))
        validated.append({
            "node_index": index,
            "sto": sto,
            "oracle_binary_coefficients_v": oracle,
            "casadi_scalar_v": scalar_casadi,
        })
    return check, validated


def _flat_shape(expression: Any, size: int) -> tuple[list[int], bool]:
    shape = getattr(expression, "shape", None)
    try:
        dimensions = [int(value) for value in shape]
    except (TypeError, ValueError):
        return [int(size)], True
    if not dimensions or math.prod(dimensions) != size:
        return [int(size)], True
    return dimensions, False


def _array_record(values: np.ndarray, shape: Sequence[int]) -> dict[str, Any]:
    finite = np.isfinite(values)
    return {
        "shape": [int(value) for value in shape],
        "flat_size": int(values.size),
        "finite": bool(finite.all()),
        "values": [float(value) if is_finite else None
                   for value, is_finite in zip(values, finite, strict=True)],
    }


def _casadi_value(value: Any, label: str) -> tuple[np.ndarray, list[int]]:
    dense = value.full() if callable(getattr(value, "full", None)) else value
    native_shape = [int(dimension) for dimension in np.asarray(dense).shape]
    values = _array(dense, label, vector=True)
    return values, native_shape


def _decimal_difference(left: float, right: float) -> str:
    with localcontext() as context:
        context.prec = 110
        return str(Decimal.from_float(float(left)) - Decimal.from_float(float(right)))


def _precision_comparison(
    symbol_report: Mapping[str, Any],
    comparisons: Mapping[str, Any],
    precision_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    sto_report = _reference_variable(symbol_report, PRECISION_VARIABLE_NAMES[1])
    if sto_report is None:
        return _unavailable("processed_surface_stoichiometry_unavailable")
    try:
        symbol_sto = _reported_values(sto_report, "processed surface stoichiometry")
    except ValueError:
        return _unavailable("processed_surface_stoichiometry_nonfinite")
    sto_comparison = comparisons.get(PRECISION_VARIABLE_NAMES[1])
    if not isinstance(sto_comparison, Mapping) or sto_comparison.get("available") is not True:
        return _unavailable("casadi_surface_stoichiometry_comparison_unavailable")
    try:
        casadi_sto = _reported_values(sto_comparison["casadi"], "CasADi surface stoichiometry")
    except (KeyError, ValueError):
        return _unavailable("casadi_surface_stoichiometry_comparison_unavailable")
    ocp_comparison = comparisons.get(PRECISION_VARIABLE_NAMES[2])
    if not isinstance(ocp_comparison, Mapping) or ocp_comparison.get("available") is not True:
        return _unavailable("processed_ocp_comparison_unavailable")
    symbol_ocp = _reported_values(ocp_comparison["symbol"], "processed OCP")
    casadi_ocp = _reported_values(ocp_comparison["casadi"], "CasADi OCP")
    if (symbol_sto.size != len(precision_nodes) or casadi_sto.size != len(precision_nodes)
            or symbol_ocp.size != len(precision_nodes) or casadi_ocp.size != len(precision_nodes)):
        return _unavailable(
            "processed_values_do_not_match_five_reference_nodes",
            symbol_sto_size=int(symbol_sto.size), casadi_sto_size=int(casadi_sto.size),
            symbol_ocp_size=int(symbol_ocp.size), casadi_ocp_size=int(casadi_ocp.size),
        )
    nodes = []
    for index, (symbol_sto_value, casadi_sto_value, symbol_v, casadi_v, reference) in enumerate(
        zip(symbol_sto, casadi_sto, symbol_ocp, casadi_ocp, precision_nodes, strict=True)
    ):
        if not all(np.isfinite(value) for value in (
            symbol_sto_value, casadi_sto_value, symbol_v, casadi_v
        )):
            nodes.append({"node_index": index, "available": False, "reason": "nonfinite_processed_value"})
            continue
        reference_sto = float(reference["sto"])
        symbol_sto_exact = float(symbol_sto_value) == reference_sto
        casadi_sto_exact = float(casadi_sto_value) == reference_sto
        with localcontext() as context:
            context.prec = 110
            oracle = reference["oracle_binary_coefficients_v"]
            nodes.append({
                "node_index": index,
                "available": True,
                "reference_sto": reference_sto,
                "symbol_sto": float(symbol_sto_value),
                "symbol_sto_exact_match": symbol_sto_exact,
                "symbol_sto_minus_reference_sto": _decimal_difference(
                    float(symbol_sto_value), reference_sto
                ),
                "casadi_sto": float(casadi_sto_value),
                "casadi_sto_exact_match": casadi_sto_exact,
                "casadi_sto_minus_reference_sto": _decimal_difference(
                    float(casadi_sto_value), reference_sto
                ),
                "processed_symbol_ocp_v": float(symbol_v),
                "processed_casadi_ocp_v": float(casadi_v),
                "reference_casadi_scalar_v": float(reference["casadi_scalar_v"]),
                "reference_casadi_version": reference.get("reference_casadi_version"),
                "oracle_binary_coefficients_v": str(oracle),
                "symbol_minus_oracle_v": str(Decimal.from_float(float(symbol_v)) - oracle),
                "casadi_minus_oracle_v": str(Decimal.from_float(float(casadi_v)) - oracle),
                "symbol_difference_qualification": (
                    "same_sto_input" if symbol_sto_exact else "includes_sto_input_difference"
                ),
                "casadi_difference_qualification": (
                    "same_sto_input" if casadi_sto_exact else "includes_sto_input_difference"
                ),
                "difference_qualification": (
                    "same_sto_input" if symbol_sto_exact and casadi_sto_exact
                    else "includes_sto_input_difference"
                ),
            })
    return {
        "available": all(node.get("available") is True for node in nodes),
        "source_path": _PRECISION_SOURCE_PATH,
        "source_sha256": _PRECISION_SOURCE_SHA256,
        "nodes": nodes,
    }


def audit_native_expression_backends(
    *, model: Any, failure_context: Mapping[str, Any], inputs: dict[str, numbers.Real],
    reference_equations: Mapping[str, Any], scalar_precision_reference: Mapping[str, Any],
    pybamm_module: Any = None, casadi_module: Any = None,
) -> dict[str, Any]:
    """Compare one saved-row PyBaMM Symbol evaluation with one CasADi expression call.

    This is a read-only expression diagnostic. It does not construct a model, invoke a
    solver, estimate an ODE residual, or claim parameter truth or backend acceptance.
    """
    if not isinstance(reference_equations, Mapping):
        raise ValueError("reference_equations must be a mapping")
    if not isinstance(scalar_precision_reference, Mapping):
        raise ValueError("scalar_precision_reference must be a mapping")

    symbol_report = audit_native_return_state(
        model=model,
        failure_context=failure_context,
        inputs=inputs,
        variable_names=PRECISION_VARIABLE_NAMES,
        pybamm_module=pybamm_module,
    )
    reference_check = _reference_comparison(symbol_report, reference_equations)
    report: dict[str, Any] = {
        "schema": "joule_mj1_failure_expression_backend_audit.v1",
        "status": "reference_mismatch",
        "symbol_audit": symbol_report,
        "reference_comparison": reference_check,
        "comparisons": {
            "rhs": _unavailable("reference_gate_not_satisfied"),
            "algebraic": _unavailable("reference_gate_not_satisfied"),
            **{name: _unavailable("reference_gate_not_satisfied") for name in PRECISION_VARIABLE_NAMES},
        },
        "precision_comparison": _unavailable("reference_gate_not_satisfied"),
        "casadi_expression_backend_evaluated": False,
        "native_backend_evaluated": False,
        "rhs_semantics": "processed_differential_equation_rhs_not_ode_residual",
        "ode_residual": _unavailable("native_yp_not_saved"),
        "full_dae_residual": _unavailable("native_yp_not_saved"),
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "state_modified": False,
    }
    if not reference_check["matched"]:
        return report

    try:
        precision_check, precision_nodes = _precision_reference_nodes(scalar_precision_reference)
    except ValueError as error:
        report["status"] = "precision_reference_unavailable"
        report["precision_comparison"] = _unavailable("invalid_precision_reference", detail=str(error))
        return report

    variable_results = {
        item.get("name"): item for item in symbol_report["variables"]
        if isinstance(item, Mapping)
    }
    missing = [name for name in PRECISION_VARIABLE_NAMES
               if variable_results.get(name, {}).get("status") != "available"]
    if missing:
        report["status"] = "required_variable_unavailable"
        report["missing_variables"] = missing
        for name in missing:
            item = variable_results.get(name, {})
            report["comparisons"][name] = _unavailable(
                item.get("reason", "not_found") if isinstance(item, Mapping) else "not_found"
            )
        return report

    if casadi_module is None:
        try:
            import casadi as casadi_module
        except ImportError as error:
            report["status"] = "casadi_backend_unavailable"
            report["backend_error"] = {
                "reason": "casadi_import_failed", "exception_type": type(error).__name__,
            }
            return report
    version_data = precision_check.get("versions")
    reference_casadi_version = (
        version_data.get("casadi") if isinstance(version_data, Mapping) else None
    )
    current_casadi_version = getattr(casadi_module, "__version__", None)
    for node in precision_nodes:
        node["reference_casadi_version"] = reference_casadi_version
    report["casadi_version"] = current_casadi_version
    report["scalar_precision_reference_casadi_version"] = reference_casadi_version
    report["casadi_version_matches_scalar_reference"] = (
        current_casadi_version == reference_casadi_version
        if reference_casadi_version is not None else None
    )

    t_value = float(symbol_report["native_returned_time_s"])
    raw_state = failure_context["raw_solution"]["y"]["last_state"]["raw_scaled_values"]
    y_value = np.asarray(raw_state, dtype=np.float64).reshape((-1, 1)).copy()
    y_value.setflags(write=False)
    numeric_inputs = dict(symbol_report["inputs"])
    expressions: list[tuple[str, Any, dict[str, Any]]] = [
        ("rhs", model.concatenated_rhs, symbol_report["rhs"]),
        ("algebraic", model.concatenated_algebraic, symbol_report["algebraic"]),
    ]
    for name in PRECISION_VARIABLE_NAMES:
        try:
            expression = model.get_processed_variable_or_event(name)
        except Exception as error:
            report["status"] = "required_variable_unavailable"
            report["comparisons"][name] = _unavailable(
                "processed_variable_lookup_failed", exception_type=type(error).__name__
            )
            return report
        expressions.append((name, expression, variable_results[name]))

    try:
        t_symbol = casadi_module.MX.sym("failure_audit_t")
        y_symbol = casadi_module.MX.sym("failure_audit_y", y_value.size, 1)
        casadi_input_symbols = {
            name: casadi_module.MX.sym(f"failure_audit_input_{index}")
            for index, name in enumerate(numeric_inputs)
        }
    except Exception as error:
        report["status"] = "casadi_backend_unavailable"
        report["backend_error"] = {
            "reason": "symbol_construction_failed", "exception_type": type(error).__name__,
        }
        return report
    report["casadi_function_bindings"] = {
        "ordered_inputs": ["t", "y", *casadi_input_symbols],
        "time_s": t_value,
        "state_shape": [int(y_value.shape[0]), int(y_value.shape[1])],
        "state_readonly": not y_value.flags.writeable,
        "state_perturbation": 0.0,
        "named_inputs": [
            {
                "name": name,
                "symbol": f"failure_audit_input_{index}",
                "value": numeric_inputs[name],
            }
            for index, name in enumerate(casadi_input_symbols)
        ],
    }
    converted = []
    for name, expression, _ in expressions:
        converter = getattr(expression, "to_casadi", None)
        if not callable(converter):
            report["status"] = "casadi_backend_unavailable"
            report["backend_error"] = {"expression": name, "reason": "to_casadi_unavailable"}
            return report
        try:
            converted.append(converter(
                t=t_symbol, y=y_symbol, inputs=casadi_input_symbols,
            ))
        except Exception as error:
            report["status"] = "casadi_backend_unavailable"
            report["backend_error"] = {
                "expression": name, "reason": "expression_conversion_failed",
                "exception_type": type(error).__name__,
            }
            return report

    try:
        function = casadi_module.Function(
            "joule_mj1_failure_expression_backend_audit",
            [t_symbol, y_symbol, *casadi_input_symbols.values()], converted,
        )
    except Exception as error:
        report["status"] = "casadi_backend_unavailable"
        report["backend_error"] = {
            "reason": "function_construction_failed", "exception_type": type(error).__name__,
        }
        return report
    try:
        outputs = function(
            t_value, y_value,
            *[numeric_inputs[name] for name in casadi_input_symbols],
        )
    except Exception as error:
        report["status"] = "casadi_backend_unavailable"
        report["backend_error"] = {
            "reason": "function_evaluation_failed", "exception_type": type(error).__name__,
        }
        return report
    report["casadi_expression_backend_evaluated"] = True
    report["casadi_function_evaluation_count"] = 1
    if not isinstance(outputs, (tuple, list)):
        outputs = (outputs,)
    if len(outputs) != len(expressions):
        report["status"] = "casadi_backend_unavailable"
        report["backend_error"] = {"reason": "function_output_count_mismatch"}
        return report

    for (name, expression, symbol_data), output in zip(expressions, outputs, strict=True):
        symbol_values = _reported_values(symbol_data, name)
        try:
            casadi_values, casadi_shape = _casadi_value(output, f"CasADi {name}")
        except ValueError as error:
            report["status"] = "casadi_backend_unavailable"
            report["backend_error"] = {
                "expression": name, "reason": "unsupported_casadi_output",
                "detail": str(error),
            }
            return report
        symbol_shape, shape_inferred = _flat_shape(expression, symbol_values.size)
        comparison: dict[str, Any] = {
            "symbol": _array_record(symbol_values, symbol_shape),
            "symbol_shape_inferred_from_flat_report": shape_inferred,
            "casadi": {
                **_array_record(casadi_values, casadi_shape),
                "flattened_shape": [int(casadi_values.size)],
            },
        }
        if symbol_values.size != casadi_values.size:
            comparison["available"] = False
            comparison["reason"] = "symbol_casadi_size_mismatch"
            comparison["difference_casadi_minus_symbol"] = _unavailable(
                "symbol_casadi_size_mismatch",
                symbol_size=int(symbol_values.size), casadi_size=int(casadi_values.size),
            )
        else:
            difference = casadi_values - symbol_values
            comparison["difference_casadi_minus_symbol"] = _array_record(
                difference, [int(difference.size)]
            )
            if np.isfinite(symbol_values).all() and np.isfinite(casadi_values).all():
                comparison["available"] = True
            else:
                comparison["available"] = False
                comparison["reason"] = "nonfinite_symbol_or_casadi_values"
        report["comparisons"][name] = comparison

    if not np.array_equal(y_value[:, 0], np.asarray(raw_state, dtype=np.float64)) or y_value.flags.writeable:
        raise RuntimeError("CasADi expression evaluation modified the read-only saved state copy")
    report["precision_comparison"] = _precision_comparison(
        symbol_report, report["comparisons"], precision_nodes
    )
    required_comparisons = ["rhs", "algebraic", *PRECISION_VARIABLE_NAMES]
    comparisons_available = all(
        report["comparisons"][name].get("available") is True
        for name in required_comparisons
    )
    if comparisons_available and report["precision_comparison"].get("available") is True:
        report["status"] = "casadi_expressions_evaluated"
    else:
        report["status"] = "casadi_comparison_incomplete"
    return report


def _jacobian_block(pybamm: Any, g: Any, n: int, n_rhs: int,
                    t: float, y: np.ndarray, inputs: dict[str, float]) -> dict[str, Any]:
    n_alg = n - n_rhs
    if n_alg == 0:
        return _unavailable("no_algebraic_equations")
    try:
        jac = pybamm.Jacobian().jac(g, pybamm.StateVector(slice(0, n)))
    except Exception as error:
        return _unavailable("jacobian_construction_failed", exception_type=type(error).__name__)
    try:
        evaluated = jac.evaluate(t=t, y=y, inputs=inputs)
        if not hasattr(evaluated, "shape"):
            evaluated = np.asarray(evaluated)
        block = evaluated[:, n_rhs:]
        if hasattr(block, "toarray"):
            block = block.toarray()
        block = np.asarray(block, dtype=np.float64)
        if block.shape != (n_alg, n_alg):
            return _unavailable("jacobian_block_shape_mismatch", shape=list(block.shape))
    except Exception as error:
        return _unavailable("jacobian_evaluation_failed", exception_type=type(error).__name__)
    finite = bool(np.isfinite(block).all())
    info = {"shape": [int(x) for x in block.shape], "finite": finite,
            "coordinates": "derivative_wrt_raw_scaled_state",
            "matrix_semantics": "d(algebraic)/dy_alg; not IDA full Newton matrix"}
    if not finite:
        return _unavailable("nonfinite_jacobian_block", **info)
    try:
        singular = np.linalg.svd(block, compute_uv=False)
    except Exception as error:
        return _unavailable("svd_failed", **info, exception_type=type(error).__name__)
    if not np.isfinite(singular).all():
        return _unavailable("nonfinite_singular_values", **info)
    smallest = float(singular[-1]) if singular.size else 0.0
    condition = float(singular[0] / smallest) if smallest > 0 else None
    if condition is not None and not math.isfinite(condition):
        condition = None
    return {"available": True, **info, "singular_values": [float(x) for x in singular],
            "condition_number": condition}


def _variables(model: Any, names: Sequence[str], t: float, y: np.ndarray,
               inputs: dict[str, float]) -> list[dict[str, Any]]:
    results, getter = [], getattr(model, "get_processed_variable_or_event", None)
    for name in names:
        if not callable(getter):
            results.append({"name": name, "status": "unavailable", "reason": "lookup_unavailable"})
            continue
        try:
            expr = getter(name)
        except Exception:
            results.append({"name": name, "status": "unavailable", "reason": "not_found"})
            continue
        try:
            value = expr.evaluate(t=t, y=y, inputs=inputs)
            shape = [int(x) for x in np.asarray(value).shape]
            values = _array(value, f"variable {name}")
        except ValueError as error:
            reason = "value_limit_exceeded" if "state bound" in str(error) else "evaluation_failed"
            results.append({"name": name, "status": "unavailable", "reason": reason})
            continue
        except Exception:
            results.append({"name": name, "status": "unavailable", "reason": "evaluation_failed"})
            continue
        results.append({"name": name, "status": "available", "shape": shape, **_stats(values)})
    return results

def audit_native_return_state(
    *, model: Any, failure_context: Mapping[str, Any], inputs: dict[str, numbers.Real],
    variable_names: Sequence[str] = (), pybamm_module: Any = None,
) -> dict[str, Any]:
    """Evaluate one saved row; RHS is an equation right-hand side, not an ODE residual."""
    if pybamm_module is None:
        import pybamm as pybamm_module
    if getattr(pybamm_module, "__version__", None) != _VERSION:
        raise RuntimeError(f"failure equation audits require PyBaMM {_VERSION}")
    if not isinstance(failure_context, Mapping):
        raise ValueError("failure_context must be a mapping")
    if failure_context.get("schema") != "joule_mj1_idaklu_failure_context.v1":
        raise ValueError("unsupported failure_context schema")
    if failure_context.get("status") != "captured":
        raise ValueError("failure_context status must be captured")
    if getattr(model, "is_discretised", None) is not True:
        raise ValueError("model must already be discretised")

    raw = failure_context.get("raw_solution")
    if not isinstance(raw, Mapping):
        raise ValueError("failure context has no raw solution")
    flag, time, state_field = raw.get("flag"), raw.get("t"), raw.get("y")
    if (not isinstance(flag, Mapping) or flag.get("available") is not True
            or isinstance(flag.get("value"), bool)
            or not isinstance(flag.get("value"), numbers.Integral) or int(flag["value"]) >= 0):
        raise ValueError("failure context must contain a negative native flag")
    if not isinstance(time, Mapping) or not isinstance(state_field, Mapping):
        raise ValueError("failure context is missing native time or state metadata")
    try:
        t = _finite(time.get("last_value"))
    except ValueError as error:
        raise ValueError("native returned time must be finite") from error
    last = state_field.get("last_state")
    if (not isinstance(last, Mapping) or last.get("layout") != "(t, n_states)"
            or last.get("sample_scope") != "one_returned_last_time_row"):
        raise ValueError("failure context has no supported last state row")
    values = last.get("raw_scaled_values")
    if not isinstance(values, list) or not 0 < len(values) <= _MAX_STATES:
        raise ValueError("failure context state is empty or exceeds the state bound")
    state = np.asarray([_finite(x) for x in values], dtype=np.float64)
    n = len(values)

    saved = failure_context.get("model")
    count = saved.get("state_count") if isinstance(saved, Mapping) else None
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or int(count) != n:
        raise ValueError("failure context state count does not match the last row")
    saved_slices = _metadata(saved, "captured", n)
    actual = _model(model, pybamm_module)
    if actual.get("state_count") != n:
        raise ValueError("discretised model state count does not match the capture")
    actual_slices = _metadata(actual, "discretised", n)
    if actual_slices != saved_slices:
        raise ValueError("discretised model y_slices metadata does not match the capture")

    if not isinstance(inputs, dict):
        raise ValueError("inputs must be an explicit finite numeric dict")
    numeric_inputs = {}
    for name, value in inputs.items():
        if not isinstance(name, str) or not name:
            raise ValueError("inputs must have non-empty string keys")
        try:
            numeric_inputs[name] = _finite(value)
        except ValueError as error:
            raise ValueError("inputs must contain only finite numeric values") from error
    if isinstance(variable_names, str) or not isinstance(variable_names, Sequence):
        raise ValueError("variable_names must be a sequence of unique strings")
    names = list(variable_names)
    if (len(names) > _MAX_VARIABLES or any(not isinstance(x, str) or not x for x in names)
            or len(set(names)) != len(names)):
        raise ValueError("variable_names must contain at most 32 unique non-empty strings")

    y = state.reshape((-1, 1)).copy()
    y.setflags(write=False)
    rhs_expr, g = getattr(model, "concatenated_rhs", None), getattr(model, "concatenated_algebraic", None)
    if not callable(getattr(rhs_expr, "evaluate", None)) or not callable(getattr(g, "evaluate", None)):
        raise ValueError("discretised model has no evaluable RHS/algebraic expressions")
    rhs = _array(rhs_expr.evaluate(t=t, y=y, inputs=numeric_inputs), "RHS", vector=True)
    algebraic = _array(g.evaluate(t=t, y=y, inputs=numeric_inputs), "algebraic equations", vector=True)
    if rhs.size + algebraic.size != n:
        raise ValueError("RHS and algebraic vector lengths do not match the saved state count")
    if not np.array_equal(y[:, 0], state) or y.flags.writeable:
        raise RuntimeError("equation evaluation modified the read-only saved state copy")

    jacobian = _jacobian_block(pybamm_module, g, n, rhs.size, t, y, numeric_inputs)
    variables = _variables(model, names, t, y, numeric_inputs)
    if not np.array_equal(y[:, 0], state) or y.flags.writeable:
        raise RuntimeError("diagnostic evaluation modified the read-only saved state copy")
    rhs_stats, alg_stats = _stats(rhs), _stats(algebraic)
    return {
        "schema": _SCHEMA, "status": "equations_evaluated", "pybamm_version": _VERSION,
        "native_returned_time_s": t, "state_count": n, "inputs": dict(numeric_inputs),
        "rhs_semantics": "processed_differential_equation_rhs_not_ode_residual", "rhs": rhs_stats,
        "algebraic": alg_stats, "g_max_abs": alg_stats["max_abs"],
        "ode_residual": _unavailable("native_yp_not_saved"),
        "full_dae_residual": _unavailable("native_yp_not_saved"),
        "algebraic_jacobian_block": jacobian, "variables": variables,
        "parameter_truth_available": False, "verdict_emitted": False,
        "state_modified": False,
    }


def _raw_vector_field(field: Any, label: str) -> tuple[tuple[int, ...], int]:
    if (not isinstance(field, Mapping) or field.get("available") is not True
            or field.get("supported") is not True or field.get("numeric_dtype") is not True):
        raise ValueError(f"{label} native array metadata is unavailable or unsupported")
    shape = field.get("shape")
    if (not isinstance(shape, list) or not shape
            or any(isinstance(value, bool) or not isinstance(value, numbers.Integral)
                   or int(value) <= 0 for value in shape)):
        raise ValueError(f"{label} native array shape is invalid")
    shape_tuple = tuple(int(value) for value in shape)
    if len(shape_tuple) > 2:
        raise ValueError(f"{label} native array shape has an unsupported layout")
    try:
        dtype = np.dtype(field.get("dtype"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} native array dtype is invalid") from error
    if dtype.kind not in {"f", "i", "u"} or dtype.itemsize > 8:
        raise ValueError(f"{label} native array dtype is unsupported")
    size = field.get("size")
    if (isinstance(size, bool) or not isinstance(size, numbers.Integral)
            or int(size) != math.prod(shape_tuple)):
        raise ValueError(f"{label} native array size does not match its shape")
    return shape_tuple, int(size)


def _last_raw_vector(field: Any, label: str, expected_size: int) -> tuple[np.ndarray, str]:
    if not isinstance(field, Mapping):
        raise ValueError(f"{label} native field is missing")
    last = field.get("last_state")
    if (not isinstance(last, Mapping) or last.get("layout") != "(t, n_states)"
            or last.get("sample_scope") != "one_returned_last_time_row"):
        raise ValueError(f"{label} last returned state layout is invalid")
    values = last.get("raw_scaled_values")
    if not isinstance(values, list) or len(values) != expected_size:
        raise ValueError(f"{label} last returned state count does not match metadata")
    finite_count, nonfinite_count = last.get("finite_count"), last.get("nonfinite_count")
    if (isinstance(finite_count, bool) or not isinstance(finite_count, numbers.Integral)
            or int(finite_count) != expected_size
            or isinstance(nonfinite_count, bool)
            or not isinstance(nonfinite_count, numbers.Integral)
            or int(nonfinite_count) != 0):
        raise ValueError(f"{label} last returned state finite metadata is inconsistent")
    try:
        vector = np.asarray([_finite(value) for value in values], dtype=np.float64)
    except ValueError as error:
        raise ValueError(f"{label} last returned state must contain only finite values") from error
    return vector, str(last["layout"])


def _returned_state_and_derivative(
    failure_context: Mapping[str, Any], model: Any,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, Any]]:
    if not isinstance(failure_context, Mapping):
        raise ValueError("failure_context must be a mapping")
    raw = failure_context.get("raw_solution")
    if not isinstance(raw, Mapping):
        raise ValueError("failure context has no raw solution")
    time_field = raw.get("t")
    time_shape, time_size = _raw_vector_field(time_field, "time")
    if len(time_shape) != 1:
        raise ValueError("native returned time must have a one-dimensional shape")
    if not isinstance(time_field, Mapping):
        raise ValueError("native returned time metadata is missing")
    try:
        returned_time = _finite(time_field.get("last_value"))
    except ValueError as error:
        raise ValueError("native returned time must be finite") from error
    time_tail = time_field.get("tail_values")
    if (not isinstance(time_tail, list) or not time_tail
            or _finite(time_tail[-1]) != returned_time):
        raise ValueError("native returned time tail does not match its last value")

    saved_model = failure_context.get("model")
    state_count = saved_model.get("state_count") if isinstance(saved_model, Mapping) else None
    if (isinstance(state_count, bool) or not isinstance(state_count, numbers.Integral)
            or not 0 < int(state_count) <= _MAX_STATES):
        raise ValueError("captured model state count is unavailable or exceeds the state bound")
    state_count = int(state_count)
    try:
        model_state_count = model.len_rhs_and_alg
    except AttributeError as error:
        raise ValueError("discretised model state count is unavailable") from error
    if (isinstance(model_state_count, bool)
            or not isinstance(model_state_count, numbers.Integral)):
        raise ValueError("discretised model state count is invalid")
    model_state_count = int(model_state_count)
    if model_state_count != state_count:
        raise ValueError("captured and discretised model state counts do not match")

    y_field, yp_field = raw.get("y"), raw.get("yp")
    if not isinstance(y_field, Mapping):
        raise ValueError("native y state field is missing")
    if not isinstance(yp_field, Mapping):
        raise ValueError("native yp derivative field is missing")
    y_shape, y_size = _raw_vector_field(y_field, "y")
    yp_shape, yp_size = _raw_vector_field(yp_field, "yp")
    if y_shape != yp_shape:
        raise ValueError("native y and yp shapes do not match")
    if y_size != yp_size or y_size != time_size * state_count:
        raise ValueError("native y/yp sizes do not match time and state counts")
    if y_shape not in {(time_size * state_count,), (time_size, state_count)}:
        raise ValueError("native y and yp shapes do not match time and state layout")

    y_last, y_layout = _last_raw_vector(y_field, "y", state_count)
    yp_last, yp_layout = _last_raw_vector(yp_field, "yp", state_count)
    if y_layout != yp_layout:
        raise ValueError("native y and yp last-state layouts do not match")
    return returned_time, y_last, yp_last, {
        "native_returned_time_s": returned_time,
        "time_shape": list(time_shape),
        "time_size": time_size,
        "state_count": state_count,
        "y_shape": list(y_shape),
        "yp_shape": list(yp_shape),
        "state_layout": y_layout,
        "sample_scope": "one_returned_last_time_row",
    }


def _mass_matrix_snapshot(model: Any, state_count: int, differential_count: int):
    try:
        entries = model.mass_matrix.entries
    except Exception as error:
        raise ValueError("discretised model mass_matrix.entries is unavailable") from error
    shape = getattr(entries, "shape", None)
    try:
        shape_tuple = tuple(int(value) for value in shape)
    except (TypeError, ValueError) as error:
        raise ValueError("discretised mass matrix shape is unavailable") from error
    if shape_tuple != (state_count, state_count):
        raise ValueError("discretised mass matrix must be state_count by state_count")

    representation = "sparse" if callable(getattr(entries, "tocoo", None)) else "dense"
    toarray = getattr(entries, "toarray", None)
    try:
        matrix_data = toarray() if callable(toarray) else entries
        matrix = np.asarray(matrix_data)
    except Exception as error:
        raise ValueError("discretised mass matrix entries cannot be read") from error
    if (matrix.shape != (state_count, state_count)
            or matrix.dtype.kind not in {"f", "i", "u"} or matrix.dtype.itemsize > 8):
        raise ValueError("discretised mass matrix entries have an unsupported shape or dtype")
    matrix = np.asarray(matrix, dtype=np.float64).copy()
    if not np.isfinite(matrix).all():
        raise ValueError("discretised mass matrix must contain only finite values")
    if not np.all(matrix[differential_count:, :] == 0.0):
        raise ValueError("discretised mass matrix algebraic bottom rows must be all zero")

    rows, columns = np.nonzero(matrix)
    values = matrix[rows, columns]
    digest = hashlib.sha256()
    digest.update(np.asarray(shape_tuple, dtype="<i8").tobytes())
    digest.update(np.ascontiguousarray(matrix, dtype="<f8").tobytes(order="C"))
    diagonal = np.diag(matrix)
    diagonal_summary = _stats(diagonal, include_values=False)
    diagonal_summary["nonzero_count"] = int(np.count_nonzero(diagonal))
    record: dict[str, Any] = {
        "shape": list(shape_tuple),
        "nnz": int(values.size),
        "representation": representation,
        "fingerprint_sha256": digest.hexdigest(),
        "fingerprint_algorithm": "sha256(shape_i64_le || dense_f64_le_c_order)",
        "algebraic_bottom_rows_zero": True,
        "differential_row_count": differential_count,
        "algebraic_row_count": state_count - differential_count,
        "diagonal_summary": diagonal_summary,
    }
    if values.size <= 2048:
        record["coo"] = {
            "row": [int(value) for value in rows],
            "column": [int(value) for value in columns],
            "value": [float(value) for value in values],
        }
    else:
        record["coo_omitted_reason"] = "nonzero_count_exceeds_2048"
    return matrix, record


def audit_native_returned_residuals(
    *, model: Any, failure_context: Mapping[str, Any], inputs: dict[str, numbers.Real],
    reference_equations: Mapping[str, Any], scalar_precision_reference: Mapping[str, Any],
    pybamm_module: Any = None, casadi_module: Any = None,
) -> dict[str, Any]:
    """Evaluate custom unweighted static residuals at a captured native y/yp row.

    The result is F=[(M @ yp)[:nrhs] - rhs; g] for the already discretised
    model. It is not an IDA weighted residual, a failed Newton state, an atol
    comparison, or a physical acceptance result.
    """
    _, state, derivative, point = _returned_state_and_derivative(
        failure_context, model
    )
    try:
        differential_count = model.len_rhs
    except AttributeError as error:
        raise ValueError("discretised differential state count is unavailable") from error
    if (isinstance(differential_count, bool)
            or not isinstance(differential_count, numbers.Integral)
            or not 0 <= int(differential_count) <= state.size):
        raise ValueError("discretised differential state count is invalid")
    differential_count = int(differential_count)
    mass_matrix, mass_matrix_report = _mass_matrix_snapshot(
        model, state.size, differential_count
    )
    with np.errstate(over="ignore", invalid="ignore"):
        mass_times_yp = mass_matrix @ derivative

    if pybamm_module is None:
        import pybamm as pybamm_module
    expression_report = audit_native_expression_backends(
        model=model,
        failure_context=failure_context,
        inputs=inputs,
        reference_equations=reference_equations,
        scalar_precision_reference=scalar_precision_reference,
        pybamm_module=pybamm_module,
        casadi_module=casadi_module,
    )
    expression_only = {
        "available": False,
        "reason": "expression_backend_does_not_compute_residuals",
        "detail": "returned yp and the custom static residual are reported by the parent audit",
    }
    for expression_stage in (expression_report, expression_report.get("symbol_audit")):
        if isinstance(expression_stage, dict):
            for name in ("ode_residual", "full_dae_residual"):
                expression_stage[name] = dict(expression_only)
    captured_model = failure_context.get("model")
    actual_model = _model(model, pybamm_module)
    captured_slices = _metadata(captured_model, "captured", state.size)
    discretised_slices = _metadata(actual_model, "discretised", state.size)
    metadata_gate = {
        "passed": captured_slices == discretised_slices,
        "state_count": state.size,
        "captured_y_slices": captured_slices,
        "discretised_y_slices": discretised_slices,
        "scale_reference_metadata_matched": captured_slices == discretised_slices,
    }

    report: dict[str, Any] = {
        "schema": "joule_mj1_failure_returned_residuals_audit.v1",
        "status": "returned_residuals_incomplete",
        "point": {**point, "point_unmodified": True},
        "model_metadata_gate": metadata_gate,
        "native_yp": {
            "source": "raw_solution.yp.last_state.raw_scaled_values",
            "raw_scaled": True,
            **_stats(derivative),
        },
        "mass_matrix": mass_matrix_report,
        "mass_matrix_times_yp": _stats(mass_times_yp),
        "residual_definition": "custom_unweighted_static_F=[(M@yp)[:nrhs]-rhs;g]",
        "backend_residuals": {
            "symbol": _unavailable("complete_backend_comparison_not_available"),
            "casadi": _unavailable("complete_backend_comparison_not_available"),
        },
        "expression_backend_audit": expression_report,
        "native_backend_evaluated": False,
        "native_ida_weighted_residual": _unavailable(
            "ida_weights_and_failed_newton_state_are_not_available"
        ),
        "atol_comparison_performed": False,
        "physical_acceptance_evaluated": False,
        "operations": {
            "integration_count": 0,
            "initial_condition_solve_count": 0,
            "algebraic_solve_count": 0,
        },
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "state_modified": False,
    }
    if (expression_report.get("status") != "casadi_expressions_evaluated"
            or metadata_gate["passed"] is not True):
        return report

    symbol_audit = expression_report.get("symbol_audit")
    if not isinstance(symbol_audit, Mapping):
        return report
    symbol_rhs = _reported_values(symbol_audit.get("rhs", {}), "Symbol RHS")
    symbol_algebraic = _reported_values(symbol_audit.get("algebraic", {}), "Symbol algebraic")
    casadi_rhs_record = expression_report.get("comparisons", {}).get("rhs", {}).get("casadi")
    casadi_alg_record = expression_report.get("comparisons", {}).get("algebraic", {}).get("casadi")
    if not isinstance(casadi_rhs_record, Mapping) or not isinstance(casadi_alg_record, Mapping):
        return report
    casadi_rhs = _reported_values(casadi_rhs_record, "CasADi RHS")
    casadi_algebraic = _reported_values(casadi_alg_record, "CasADi algebraic")
    if (symbol_rhs.size != differential_count or casadi_rhs.size != differential_count
            or symbol_algebraic.size != state.size - differential_count
            or casadi_algebraic.size != state.size - differential_count):
        report["backend_residuals"] = {
            "symbol": _unavailable("equation_block_sizes_do_not_match_mass_matrix"),
            "casadi": _unavailable("equation_block_sizes_do_not_match_mass_matrix"),
        }
        return report

    with np.errstate(over="ignore", invalid="ignore"):
        symbol_differential = mass_times_yp[:differential_count] - symbol_rhs
        casadi_differential = mass_times_yp[:differential_count] - casadi_rhs
    symbol_static = np.concatenate((symbol_differential, symbol_algebraic))
    casadi_static = np.concatenate((casadi_differential, casadi_algebraic))
    report["backend_residuals"] = {
        "symbol": {
            "differential_residual": _stats(symbol_differential),
            "algebraic_residual": _stats(symbol_algebraic),
            "custom_static_F": _stats(symbol_static),
        },
        "casadi": {
            "differential_residual": _stats(casadi_differential),
            "algebraic_residual": _stats(casadi_algebraic),
            "custom_static_F": _stats(casadi_static),
        },
    }
    both_finite = bool(
        np.isfinite(mass_times_yp).all()
        and np.isfinite(symbol_static).all()
        and np.isfinite(casadi_static).all()
    )
    report["status"] = (
        "returned_residuals_evaluated" if both_finite
        else "returned_residuals_incomplete"
    )
    return report


_OCP_CANDIDATE_SCHEMA = "joule_mj1_failure_ocp_candidate_audit.v1"


def _candidate_values(report: Mapping[str, Any], label: str) -> np.ndarray:
    values = _reported_values(report, label)
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{label} is empty or contains non-finite values")
    return values


def _candidate_symbol_values(report: Mapping[str, Any], label: str) -> dict[str, np.ndarray]:
    values = {name: _candidate_values(report.get(name, {}), f"{label} Symbol {name}")
              for name in ("rhs", "algebraic")}
    variables = {item.get("name"): item for item in report.get("variables", [])
                 if isinstance(item, Mapping)}
    for name in PRECISION_VARIABLE_NAMES:
        item = variables.get(name)
        if not isinstance(item, Mapping) or item.get("status") != "available":
            raise ValueError(f"{label} Symbol variable {name} is unavailable")
        values[name] = _candidate_values(item, f"{label} Symbol {name}")
    return values


def _candidate_difference(baseline: Any, candidate: Any, label: str) -> dict[str, Any]:
    baseline_array = np.asarray(baseline, dtype=np.float64)
    candidate_array = np.asarray(candidate, dtype=np.float64)
    if baseline_array.shape != candidate_array.shape:
        raise ValueError(f"{label} shape differs between baseline and candidate")
    if (not np.isfinite(baseline_array).all()
            or not np.isfinite(candidate_array).all()):
        raise ValueError(f"{label} contains non-finite values")
    difference = candidate_array - baseline_array
    if not np.isfinite(difference).all():
        raise ValueError(f"{label} difference contains non-finite values")
    return {
        "shape": [int(value) for value in baseline_array.shape],
        "baseline": _stats(baseline_array.reshape(-1), include_values=False),
        "candidate": _stats(candidate_array.reshape(-1), include_values=False),
        "candidate_minus_baseline": _stats(difference.reshape(-1), include_values=False),
    }


def _casadi_candidate_bundle(
    *, model: Any, label: str, time: float, state: np.ndarray,
    inputs: Mapping[str, float], n_rhs: int, casadi: Any,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    t_symbol = casadi.MX.sym(f"ocp_candidate_{label}_t")
    y_symbol = casadi.MX.sym(f"ocp_candidate_{label}_y", state.size, 1)
    input_symbols = {
        name: casadi.MX.sym(f"ocp_candidate_{label}_input_{index}")
        for index, name in enumerate(inputs)
    }
    expressions = [
        ("rhs", model.concatenated_rhs),
        ("algebraic", model.concatenated_algebraic),
        *((name, model.get_processed_variable_or_event(name))
          for name in PRECISION_VARIABLE_NAMES),
    ]
    converted = []
    for name, expression in expressions:
        converter = getattr(expression, "to_casadi", None)
        if not callable(converter):
            raise ValueError(f"{label} {name} has no CasADi expression converter")
        converted.append(converter(t=t_symbol, y=y_symbol, inputs=input_symbols))
    jacobian = casadi.jacobian(converted[1], y_symbol)[:, n_rhs:]
    function = casadi.Function(
        f"joule_mj1_ocp_candidate_{label}",
        [t_symbol, y_symbol, *input_symbols.values()],
        [*converted, jacobian],
    )
    outputs = function(time, state, *[inputs[name] for name in input_symbols])
    if not isinstance(outputs, (tuple, list)) or len(outputs) != len(expressions) + 1:
        raise ValueError(f"{label} CasADi function returned an unexpected output count")
    values = {}
    for (name, _), output in zip(expressions, outputs[:-1], strict=True):
        array, _ = _casadi_value(output, f"{label} CasADi {name}")
        if not array.size or not np.isfinite(array).all():
            raise ValueError(f"{label} CasADi {name} is empty or non-finite")
        values[name] = array
    jacobian_value = outputs[-1].full() if callable(getattr(outputs[-1], "full", None)) else outputs[-1]
    jacobian_array = np.asarray(jacobian_value, dtype=np.float64)
    expected = (state.size - n_rhs, state.size - n_rhs)
    if jacobian_array.shape != expected or not np.isfinite(jacobian_array).all():
        raise ValueError(f"{label} CasADi algebraic Jacobian has an invalid shape or value")
    return values, jacobian_array


def audit_ocp_expression_candidate(
    *, baseline_model: Any, candidate_model: Any,
    failure_context: Mapping[str, Any], inputs: dict[str, numbers.Real],
    reference_returned_residuals: Mapping[str, Any],
    pybamm_module: Any = None, casadi_module: Any = None,
) -> dict[str, Any]:
    """Compare baseline/candidate expressions at one captured y/yp row.

    Models must already be discretised. This static comparison does not build a
    model, solve or initialize a DAE. The caller supplies the OCP-only candidate;
    this function does not establish its construction history or native identity.
    """
    if not isinstance(reference_returned_residuals, Mapping):
        raise ValueError("reference_returned_residuals must be a mapping")
    if (reference_returned_residuals.get("schema")
            != "joule_mj1_failure_returned_residuals_audit.v1"
            or reference_returned_residuals.get("status") != "returned_residuals_evaluated"):
        raise ValueError("reference_returned_residuals is not a completed returned-state audit")
    reference_backend = reference_returned_residuals.get("expression_backend_audit")
    reference_symbol = (
        reference_backend.get("symbol_audit")
        if isinstance(reference_backend, Mapping) else None
    )
    if (not isinstance(reference_backend, Mapping)
            or reference_backend.get("status") != "casadi_expressions_evaluated"
            or not isinstance(reference_symbol, Mapping)
            or reference_symbol.get("status") != "equations_evaluated"):
        raise ValueError("reference report has no completed expression_backend_audit.symbol_audit")

    if pybamm_module is None:
        import pybamm as pybamm_module
    time, state, derivative, point = _returned_state_and_derivative(
        failure_context, baseline_model
    )
    baseline_symbol = audit_native_return_state(
        model=baseline_model, failure_context=failure_context, inputs=inputs,
        variable_names=PRECISION_VARIABLE_NAMES, pybamm_module=pybamm_module,
    )

    ref_point = reference_returned_residuals.get("point")
    ref_metadata = reference_returned_residuals.get("model_metadata_gate")
    captured_slices = _metadata(failure_context.get("model"), "captured", state.size)
    baseline_meta = _metadata(_model(baseline_model, pybamm_module), "baseline", state.size)
    candidate_meta = _metadata(_model(candidate_model, pybamm_module), "candidate", state.size)
    if (not isinstance(ref_metadata, Mapping) or ref_metadata.get("passed") is not True
            or ref_metadata.get("state_count") != state.size
            or ref_metadata.get("discretised_y_slices") != baseline_meta):
        raise ValueError("reference returned-state model metadata is missing or mismatched")
    if not (captured_slices == baseline_meta == candidate_meta):
        raise ValueError("baseline/candidate state slices, scale, or reference differ")
    if (not isinstance(ref_point, Mapping)
            or ref_point.get("native_returned_time_s") != time
            or ref_point.get("state_count") != state.size
            or ref_point.get("state_layout") != point["state_layout"]
            or ref_point.get("sample_scope") != point["sample_scope"]):
        raise ValueError("saved y/yp point does not match the returned-state reference")

    baseline_reference = _reference_comparison(baseline_symbol, reference_symbol)
    if (not baseline_reference["matched"]
            or baseline_symbol.get("rhs_semantics") != reference_symbol.get("rhs_semantics")):
        raise ValueError("baseline Symbol audit does not exactly match the reference")
    reference_variables = {
        item.get("name"): item for item in reference_symbol.get("variables", [])
        if isinstance(item, Mapping)
    }
    baseline_variables = {
        item.get("name"): item for item in baseline_symbol.get("variables", [])
        if isinstance(item, Mapping)
    }
    for name in PRECISION_VARIABLE_NAMES[1:]:
        if (name not in reference_variables or name not in baseline_variables
                or not _equal_reported_variable(baseline_variables[name], reference_variables[name])):
            raise ValueError(f"baseline Symbol variable {name} does not exactly match the reference")

    candidate_symbol = audit_native_return_state(
        model=candidate_model, failure_context=failure_context, inputs=inputs,
        variable_names=PRECISION_VARIABLE_NAMES, pybamm_module=pybamm_module,
    )
    symbol_values = {
        "baseline": _candidate_symbol_values(baseline_symbol, "baseline"),
        "candidate": _candidate_symbol_values(candidate_symbol, "candidate"),
    }

    n_rhs = int(baseline_model.len_rhs)
    if n_rhs != int(candidate_model.len_rhs) or not 0 < n_rhs < state.size:
        raise ValueError("baseline/candidate differential-algebraic state partition differs")
    baseline_mass, baseline_mass_report = _mass_matrix_snapshot(
        baseline_model, state.size, n_rhs
    )
    candidate_mass, candidate_mass_report = _mass_matrix_snapshot(
        candidate_model, state.size, n_rhs
    )
    reference_mass = reference_returned_residuals.get("mass_matrix")
    if (not isinstance(reference_mass, Mapping)
            or reference_mass.get("shape") != baseline_mass_report["shape"]
            or baseline_mass_report["fingerprint_sha256"]
            != reference_mass.get("fingerprint_sha256")
            or baseline_mass_report["fingerprint_sha256"]
            != candidate_mass_report["fingerprint_sha256"]
            or not np.array_equal(baseline_mass, candidate_mass)):
        raise ValueError("baseline/candidate mass matrix does not match the closed reference")

    if casadi_module is None:
        import casadi as casadi_module
    numeric_inputs = dict(baseline_symbol["inputs"])
    readonly_state = state.reshape((-1, 1)).copy()
    readonly_state.setflags(write=False)
    baseline_casadi, baseline_jacobian = _casadi_candidate_bundle(
        model=baseline_model, label="baseline", time=time, state=readonly_state,
        inputs=numeric_inputs, n_rhs=n_rhs, casadi=casadi_module,
    )
    candidate_casadi, candidate_jacobian = _casadi_candidate_bundle(
        model=candidate_model, label="candidate", time=time, state=readonly_state,
        inputs=numeric_inputs, n_rhs=n_rhs, casadi=casadi_module,
    )

    casadi_values = {"baseline": baseline_casadi, "candidate": candidate_casadi}
    comparisons = {"symbol": {}, "casadi": {}}
    with np.errstate(over="ignore", invalid="ignore"):
        mass_times_yp = baseline_mass @ derivative
    if not np.isfinite(mass_times_yp).all():
        raise ValueError("mass matrix times returned yp is non-finite")
    for backend, values in (("symbol", symbol_values), ("casadi", casadi_values)):
        for name in ("rhs", "algebraic", *PRECISION_VARIABLE_NAMES):
            comparisons[backend][name] = _candidate_difference(
                values["baseline"][name], values["candidate"][name], f"{backend} {name}"
            )
        residuals = {}
        for label in ("baseline", "candidate"):
            rhs = values[label]["rhs"].reshape(-1)
            algebraic = values[label]["algebraic"].reshape(-1)
            if rhs.size != n_rhs or algebraic.size != state.size - n_rhs:
                raise ValueError(f"{backend} equation sizes do not match the saved state")
            with np.errstate(over="ignore", invalid="ignore"):
                residuals[label] = np.concatenate((mass_times_yp[:n_rhs] - rhs, algebraic))
        comparisons[backend]["custom_static_F"] = _candidate_difference(
            residuals["baseline"], residuals["candidate"], f"{backend} custom static F"
        )
    comparisons["casadi"]["algebraic_jacobian_block"] = _candidate_difference(
        baseline_jacobian, candidate_jacobian, "CasADi d(g)/d(y_alg)"
    )
    comparisons["casadi"]["algebraic_jacobian_block"].update({
        "coordinates": "d(algebraic)/d(raw_scaled_y_alg)",
        "matrix_semantics": "post-discretisation algebraic block; not IDA full Newton matrix",
    })
    if not np.array_equal(readonly_state[:, 0], state) or readonly_state.flags.writeable:
        raise RuntimeError("candidate CasADi comparison modified the saved state copy")
    return {
        "schema": _OCP_CANDIDATE_SCHEMA,
        "status": "ocp_expression_candidate_compared",
        "point": {**point, "point_unmodified": True},
        "baseline_reference_gate": {"passed": True, "reference_status": reference_returned_residuals["status"]},
        "model_metadata_gate": {
            "passed": True, "state_count": int(state.size),
            "slice_count": len(baseline_meta),
        },
        "mass_matrix": {
            "baseline_fingerprint_sha256": baseline_mass_report["fingerprint_sha256"],
            "candidate_fingerprint_sha256": candidate_mass_report["fingerprint_sha256"],
            "reference_fingerprint_sha256": reference_mass["fingerprint_sha256"],
            "baseline_matches_candidate": True,
            "baseline_matches_reference": True,
            "shape": baseline_mass_report["shape"],
        },
        "casadi_function_evaluation_count": {"baseline": 1, "candidate": 1},
        "comparisons": comparisons,
        "residual_definition": "custom_unweighted_static_F=[(M@yp)[:nrhs]-rhs;g]",
        "operations": {"integration_count": 0, "initial_condition_solve_count": 0,
                       "algebraic_solve_count": 0},
        "native_backend_evaluated": False,
        "native_ida_weighted_residual_available": False,
        "candidate_model_scope_verified": False,
        "atol_comparison_performed": False,
        "physical_acceptance_evaluated": False,
        "candidate_failure_state_equivalence_established": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "source_matched": False,
        "state_modified": False,
    }
