import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from degradation.joule_mj1_failure_equations import audit_native_return_state
from degradation.joule_mj1_idaklu_diagnostic import _model


class FakeScalar:
    def __init__(self, value):
        self.value = value


class FakeStateVector:
    def __init__(self, y_slice):
        self.y_slice = y_slice


class FakeJacobian:
    def jac(self, symbol, variable):
        if getattr(symbol, "jacobian_build_error", False):
            raise RuntimeError("fake symbolic Jacobian failure")
        symbol.jacobian_variable = variable
        return symbol.jacobian_expression


class FakePybamm:
    __version__ = "26.4.3"
    Scalar = FakeScalar
    StateVector = FakeStateVector
    Jacobian = FakeJacobian


class FakeVariable:
    def __init__(self, name, scale=1.0, reference=0.0):
        self.name = name
        self.scale = scale
        self.reference = reference


class FakeExpression:
    def __init__(self, values, *, error=None):
        self.values = values
        self.error = error
        self.calls = []

    def evaluate(self, t=None, y=None, y_dot=None, inputs=None):
        self.calls.append((t, y, y_dot, inputs))
        assert y.flags.writeable is False
        assert y_dot is None
        assert isinstance(inputs, dict)
        if self.error:
            raise self.error
        return self.values


class FakeModel:
    def __init__(self):
        self.rhs_variable = FakeVariable("differential state", 2.0, 0.5)
        self.rhs_alias = FakeVariable("differential parent alias", 2.0, 0.5)
        self.alg_variable = FakeVariable("algebraic state", 1.0, -1.0)
        self.y_slices = {
            self.rhs_variable: [slice(0, 2)],
            self.rhs_alias: [slice(0, 2)],
            self.alg_variable: [slice(2, 4)],
        }
        self.len_rhs_and_alg = 4
        self.len_rhs = 2
        self.len_alg = 2
        self.is_discretised = True
        self.concatenated_rhs = FakeExpression([1.0, np.nan])
        self.concatenated_algebraic = FakeExpression([3.0, np.inf])
        self.concatenated_algebraic.jacobian_expression = FakeExpression(
            [[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 3.0]]
        )
        self.variables = {
            "diagnostic": FakeExpression([4.0, np.inf]),
            "diagnostic_error": FakeExpression([], error=RuntimeError("bad diagnostic")),
            "diagnostic_too_large": FakeExpression(np.arange(513)),
        }

    def get_processed_variable_or_event(self, name):
        if name not in self.variables:
            raise KeyError(name)
        return self.variables[name]

    def solve(self, *args, **kwargs):
        raise AssertionError("audit must not solve")

    def step(self, *args, **kwargs):
        raise AssertionError("audit must not step")


def _context(model, values=None):
    values = [1.0, 2.0, 3.0, 4.0] if values is None else list(values)
    model_info = _model(model, FakePybamm)
    return {
        "schema": "joule_mj1_idaklu_failure_context.v1",
        "status": "captured",
        "raw_solution": {
            "flag": {"available": True, "value": -4},
            "t": {"last_value": 12.5},
            "y": {
                "last_state": {
                    "layout": "(t, n_states)",
                    "sample_scope": "one_returned_last_time_row",
                    "raw_scaled_values": values,
                    "finite_count": len(values),
                    "nonfinite_count": 0,
                }
            },
        },
        "model": model_info,
    }


def test_evaluates_bounded_equations_and_keeps_alias_rows_separate():
    model = FakeModel()
    context = _context(model)
    original_context = copy.deepcopy(context)
    original_y = np.asarray(context["raw_solution"]["y"]["last_state"]["raw_scaled_values"])
    result = audit_native_return_state(
        model=model,
        failure_context=context,
        inputs={"Current function [A]": 0.0},
        variable_names=("diagnostic", "missing", "diagnostic_error", "diagnostic_too_large"),
        pybamm_module=FakePybamm,
    )

    assert result["schema"] == "joule_mj1_failure_equations_audit.v1"
    assert result["status"] == "equations_evaluated"
    assert result["ode_residual"]["available"] is False
    assert result["full_dae_residual"]["available"] is False
    assert result["rhs"]["size"] == 2
    assert result["rhs"]["finite_count"] == 1
    assert result["rhs"]["nonfinite_count"] == 1
    assert result["rhs"]["values"] == [1.0, None]
    assert result["algebraic"]["size"] == 2
    assert result["algebraic"]["finite_count"] == 1
    assert result["algebraic"]["nonfinite_count"] == 1
    assert result["algebraic"]["values"] == [3.0, None]
    assert result["g_max_abs"] == 3.0
    jacobian = result["algebraic_jacobian_block"]
    assert jacobian["available"] is True
    assert jacobian["shape"] == [2, 2]
    assert jacobian["finite"] is True
    assert jacobian["singular_values"] == pytest.approx([3.0, 2.0])
    assert jacobian["condition_number"] == pytest.approx(1.5)
    assert jacobian["coordinates"] == "derivative_wrt_raw_scaled_state"
    assert jacobian["matrix_semantics"] == "d(algebraic)/dy_alg; not IDA full Newton matrix"
    assert "values" not in jacobian
    assert model.concatenated_algebraic.jacobian_variable.y_slice == slice(0, 4)
    assert [v["status"] for v in result["variables"]] == [
        "available", "unavailable", "unavailable", "unavailable"
    ]
    assert result["variables"][1]["reason"] == "not_found"
    assert result["variables"][3]["reason"] == "value_limit_exceeded"
    assert context == original_context
    np.testing.assert_array_equal(original_y, [1.0, 2.0, 3.0, 4.0])
    json.dumps(result, allow_nan=False)


def test_jacobian_failures_are_independent_of_rhs_and_algebraic_results(monkeypatch):
    model = FakeModel()
    model.concatenated_algebraic.jacobian_build_error = True
    result = audit_native_return_state(
        model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
    )
    assert result["algebraic_jacobian_block"]["reason"] == "jacobian_construction_failed"
    assert result["rhs"]["values"] == [1.0, None]
    assert result["algebraic"]["values"] == [3.0, None]

    model = FakeModel()
    model.concatenated_algebraic.jacobian_expression.error = RuntimeError("jac eval")
    result = audit_native_return_state(
        model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
    )
    assert result["algebraic_jacobian_block"]["reason"] == "jacobian_evaluation_failed"

    model = FakeModel()
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError()))
    result = audit_native_return_state(
        model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
    )
    assert result["algebraic_jacobian_block"]["reason"] == "svd_failed"


def test_nonfinite_jacobian_block_and_no_algebraic_block_are_unavailable():
    model = FakeModel()
    model.concatenated_algebraic.jacobian_expression.values = [
        [1.0, 0.0, np.inf, 0.0], [0.0, 1.0, 0.0, 3.0]
    ]
    result = audit_native_return_state(
        model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
    )
    assert result["algebraic_jacobian_block"]["reason"] == "nonfinite_jacobian_block"
    assert result["algebraic_jacobian_block"]["finite"] is False

    model = FakeModel()
    model.len_rhs = 4
    model.concatenated_rhs = FakeExpression([1.0, 2.0, 3.0, 4.0])
    model.concatenated_algebraic = FakeExpression([])
    result = audit_native_return_state(
        model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
    )
    assert result["algebraic_jacobian_block"]["reason"] == "no_algebraic_equations"


def test_metadata_mismatch_rejects_before_expression_evaluation():
    model = FakeModel()
    context = _context(model)
    context["model"]["y_slices"][0]["slices"][0]["stop"] = 1

    with pytest.raises(ValueError, match="metadata"):
        audit_native_return_state(
            model=model, failure_context=context, inputs={}, pybamm_module=FakePybamm
        )

    assert model.concatenated_rhs.calls == []
    assert model.concatenated_algebraic.calls == []


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda ctx: ctx.update(status="not_captured"), "status"),
        (lambda ctx: ctx["raw_solution"]["flag"].update(value=0), "flag"),
        (lambda ctx: ctx["raw_solution"]["t"].update(last_value=float("inf")), "time"),
        (lambda ctx: ctx["raw_solution"]["y"]["last_state"].update(raw_scaled_values=[1, 2]), "state"),
        (lambda ctx: ctx["raw_solution"]["y"]["last_state"].update(raw_scaled_values=[1, float("nan"), 3, 4]), "finite"),
        (lambda ctx: ctx["model"].update(y_slices_truncated=True), "truncated"),
    ],
)
def test_invalid_context_is_rejected_before_expression_evaluation(change, message):
    model = FakeModel()
    context = _context(model)
    change(context)

    with pytest.raises(ValueError, match=message):
        audit_native_return_state(
            model=model, failure_context=context, inputs={}, pybamm_module=FakePybamm
        )

    assert model.concatenated_rhs.calls == []


def test_requires_version_discretised_model_and_explicit_finite_inputs():
    model = FakeModel()
    context = _context(model)
    bad_version = SimpleNamespace(__version__="26.4.2", Scalar=FakeScalar)
    with pytest.raises(RuntimeError, match="26.4.3"):
        audit_native_return_state(model=model, failure_context=context, inputs={}, pybamm_module=bad_version)

    model.is_discretised = False
    with pytest.raises(ValueError, match="discretised"):
        audit_native_return_state(model=model, failure_context=context, inputs={}, pybamm_module=FakePybamm)

    model.is_discretised = True
    for bad_inputs in (None, {"x": True}, {"x": float("nan")}, {1: 2.0}):
        with pytest.raises(ValueError, match="inputs"):
            audit_native_return_state(model=model, failure_context=context, inputs=bad_inputs, pybamm_module=FakePybamm)


def test_rhs_and_algebraic_lengths_must_sum_to_saved_state_count():
    model = FakeModel()
    model.concatenated_algebraic = FakeExpression([1.0])
    with pytest.raises(ValueError, match="length"):
        audit_native_return_state(
            model=model, failure_context=_context(model), inputs={}, pybamm_module=FakePybamm
        )
    assert len(model.concatenated_rhs.calls) == 1
    assert len(model.concatenated_algebraic.calls) == 1
