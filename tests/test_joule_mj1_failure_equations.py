import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from degradation.joule_mj1_failure_equations import (
    NEGATIVE_CURRENT_CORRECTED_TRIAL_VARIABLE_NAMES,
    PRECISION_VARIABLE_NAMES,
    audit_ocp_expression_candidate,
    audit_negative_current_corrected_trial,
    audit_native_expression_backends,
    audit_native_returned_residuals,
    audit_native_return_state,
    audit_positive_current_candidate,
)
from degradation.joule_mj1_idaklu_diagnostic import _model


class FakeScalar:
    def __init__(self, value):
        self.value = value


class FakeStateVector:
    def __init__(self, y_slice):
        self.y_slice = y_slice
        self.y_slices = (y_slice,)
        self.evaluation_array = [
            y_slice.start <= index < y_slice.stop for index in range(y_slice.stop)
        ]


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
    StateVectorBase = FakeStateVector
    StateVectorDot = FakeStateVector
    Jacobian = FakeJacobian


class FakeVariable:
    def __init__(self, name, scale=1.0, reference=0.0):
        self.name = name
        self.scale = scale
        self.reference = reference


class FakeExpression:
    def __init__(self, values, *, error=None, casadi_builder=None):
        self.values = values
        self.error = error
        self.casadi_builder = casadi_builder
        self.calls = []
        self.casadi_conversion_calls = 0

    def evaluate(self, t=None, y=None, y_dot=None, inputs=None):
        self.calls.append((t, y, y_dot, inputs))
        assert y.flags.writeable is False
        assert y_dot is None
        assert isinstance(inputs, dict)
        if self.error:
            raise self.error
        return self.values

    def to_casadi(self, *, t=None, y=None, inputs=None, casadi_symbols=None):
        self.casadi_conversion_calls += 1
        if self.casadi_builder is None:
            raise NotImplementedError("fake expression has no CasADi conversion")
        return self.casadi_builder(t=t, y=y, inputs=inputs)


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


_POSITIVE_JTOT = "Total positive electrode interfacial current density variable [A.m-2]"
_POSITIVE_MAIN_CURRENT = "Positive electrode interfacial current density [A.m-2]"
_POSITIVE_TOTAL_CURRENT_AVERAGE = (
    "X-averaged positive electrode total interfacial current density [A.m-2]"
)
_POSITIVE_SURFACE_AREA = "Positive electrode surface area to volume ratio [m-1]"


class FakeEquation:
    def __init__(self, value, *, size=None, dependencies=(), children=(), name=None):
        self.value = value
        self.size = size
        self.dependencies = list(dependencies)
        self.children = list(children)
        self.name = name
        self.calls = []

    def evaluate(self, t=None, y=None, y_dot=None, inputs=None):
        self.calls.append((t, y, y_dot, inputs))
        assert y.flags.writeable is False
        assert y_dot is None
        return self.value(y)

    def pre_order(self):
        return [self, *self.children, *self.dependencies]


class FakeAuditModel:
    def __init__(self, *, candidate=False):
        self.is_discretised = True
        self.len_rhs = 120
        self.len_alg = 60 if candidate else 65
        self.len_rhs_and_alg = self.len_rhs + self.len_alg
        self.variables = {}

        if candidate:
            entries = [
                ("negative differential", 0, 60),
                ("positive differential", 60, 120),
                ("negative algebraic", 120, 140),
                ("positive algebraic", 140, 180),
            ]
            rhs_equations = [
                FakeEquation(lambda y: y[:60, 0], size=60, name="negative differential"),
                FakeEquation(lambda y: y[60:120, 0], size=60, name="positive differential"),
            ]
            algebraic_equations = [
                FakeEquation(lambda y: y[120:140, 0], size=20, name="negative algebraic"),
                FakeEquation(lambda y: y[140:180, 0], size=40, name="positive algebraic"),
            ]
            self.algebraic = dict(zip(
                ("negative algebraic", "positive algebraic"),
                algebraic_equations,
                strict=True,
            ))
            self.concatenated_algebraic = FakeEquation(
                lambda y: y[120:, 0] + 10, size=60,
                children=algebraic_equations, name="numpy_concatenation",
            )
            current_alias = lambda y: np.asarray([101.0, 102.0, 103.0, 104.0, 105.0])
        else:
            entries = [
                ("negative differential", 0, 60),
                ("positive differential", 60, 120),
                ("negative algebraic", 120, 140),
                (_POSITIVE_JTOT, 140, 145),
                ("positive algebraic", 145, 185),
            ]
            rhs_equations = [
                FakeEquation(lambda y: y[:60, 0], size=60, name="negative differential"),
                FakeEquation(lambda y: y[60:120, 0], size=60, name="positive differential"),
            ]
            algebraic_equations = [
                FakeEquation(lambda y: y[120:140, 0], size=20, name="negative algebraic"),
                FakeEquation(lambda y: y[140:145, 0], size=5, name=_POSITIVE_JTOT),
                FakeEquation(lambda y: y[145:185, 0], size=40, name="positive algebraic"),
            ]
            self.algebraic = dict(zip(
                ("negative algebraic", _POSITIVE_JTOT, "positive algebraic"),
                algebraic_equations,
                strict=True,
            ))
            self.concatenated_algebraic = FakeEquation(
                lambda y: y[120:, 0] + 10, size=65,
                children=algebraic_equations, name="numpy_concatenation",
            )
            current_alias = lambda y: y[140:145, 0]

        variables = [FakeVariable(name, 1.0, 0.0) for name, _, _ in entries]
        self.y_slices = {
            variable: [slice(start, stop)]
            for variable, (_, start, stop) in zip(variables, entries, strict=True)
        }
        self.rhs = dict(zip(
            ("negative differential", "positive differential"),
            rhs_equations,
            strict=True,
        ))
        self.concatenated_rhs = FakeEquation(
            lambda y: y[:120, 0] * 2, size=120,
            children=rhs_equations, name="numpy_concatenation",
        )
        self.variables[_POSITIVE_JTOT] = FakeEquation(current_alias)
        self.variables[_POSITIVE_MAIN_CURRENT] = FakeEquation(
            lambda y: np.asarray([101.0, 102.0, 103.0, 104.0, 105.0])
        )
        self.variables[_POSITIVE_TOTAL_CURRENT_AVERAGE] = FakeEquation(
            lambda y: np.asarray([17.0])
        )
        self.variables[_POSITIVE_SURFACE_AREA] = FakeEquation(
            lambda y: np.asarray([20.0, 21.0])
        )

    def get_processed_variable_or_event(self, name):
        return self.variables[name]


def _positive_current_failure_case():
    baseline = FakeAuditModel()
    candidate = FakeAuditModel(candidate=True)
    context = _context(baseline, np.arange(185, dtype=np.float64))
    return baseline, candidate, context


def test_static_positive_current_candidate_compares_projected_failure_row_once():
    baseline, candidate, context = _positive_current_failure_case()
    # The removed equation may depend on its own auxiliary state. It is omitted
    # from the retained-expression dependency scan by design.
    baseline.algebraic[_POSITIVE_JTOT].dependencies.append(FakeStateVector(slice(140, 145)))

    result = audit_positive_current_candidate(
        baseline_model=baseline,
        candidate_model=candidate,
        failure_context=context,
        inputs={"Current function [A]": 0.35},
        expected_removed_states=5,
        pybamm_module=FakePybamm,
    )

    assert result["status"] == "positive_current_candidate_static_comparison"
    assert result["native_returned_time_s"] == 12.5
    assert result["projection"]["source_state_count"] == 185
    assert result["projection"]["target_state_count"] == 180
    assert result["projection"]["dropped_width"] == 5
    assert result["differential_state_count"]["baseline"] == 120
    assert result["differential_state_count"]["candidate"] == 120
    assert result["rhs_comparison"]["exact"] is True
    assert result["retained_algebraic_comparison"]["exact"] is True
    assert result["retained_algebraic_comparison"]["max_abs_difference"] == 0.0

    # The saved baseline jtot state is deliberately off-manifold. The candidate
    # alias must match the computed baseline main current instead of that state.
    assert result["positive_outputs"]["candidate_jtot_alias_vs_baseline_main_current"][
        "exact"
    ] is True
    assert result["positive_outputs"]["x_averaged_total_current_definition"]["exact"] is True
    surface = result["positive_outputs"]["positive_surface_area"]
    assert surface["strictly_positive"] is True
    assert surface["candidate_minimum_m_inv"] == 20.0

    for model in (baseline, candidate):
        assert len(model.concatenated_rhs.calls) == 1
        assert len(model.concatenated_algebraic.calls) == 1
    assert len(baseline.variables[_POSITIVE_JTOT].calls) == 0
    assert len(baseline.variables[_POSITIVE_MAIN_CURRENT].calls) == 1
    assert len(candidate.variables[_POSITIVE_JTOT].calls) == 1
    assert len(candidate.variables[_POSITIVE_MAIN_CURRENT].calls) == 0
    for model in (baseline, candidate):
        assert len(model.variables[_POSITIVE_TOTAL_CURRENT_AVERAGE].calls) == 1
        assert len(model.variables[_POSITIVE_SURFACE_AREA].calls) == 1
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert result["failed_Newton_state_claimed"] is False
    assert result["source_matched"] is False


def test_positive_current_audit_processes_lazy_output_variables():
    baseline, candidate, context = _positive_current_failure_case()

    class UnprocessedOutput:
        def evaluate(self, **kwargs):
            raise NotImplementedError("unprocessed FunctionParameter")

    for model in (baseline, candidate):
        processed = dict(model.variables)
        model.variables = {name: UnprocessedOutput() for name in processed}
        model.get_processed_variable_or_event = processed.__getitem__

    result = audit_positive_current_candidate(
        baseline_model=baseline,
        candidate_model=candidate,
        failure_context=context,
        inputs={"Current function [A]": 0.35},
        pybamm_module=FakePybamm,
    )

    assert result["positive_outputs"]["candidate_jtot_alias_vs_baseline_main_current"][
        "exact"
    ] is True
    assert result["positive_outputs"]["positive_surface_area"]["strictly_positive"] is True


class CorrectedTrialExpression(FakeEquation):
    def __init__(self, value, casadi_value, *, size=None, children=(), name=None):
        super().__init__(value, size=size, children=children, name=name)
        self.casadi_value = casadi_value

    def to_casadi(self, *, t, y, inputs):
        return self.casadi_value(t=t, y=y, inputs=inputs)


_NEGATIVE_JTOT = "Total negative electrode interfacial current density variable [A.m-2]"
def _corrected_trial_model(casadi):
    """A toy 11-state DAE with five jtot rows after two earlier algebraic rows."""
    model = SimpleNamespace()
    model.is_discretised = True
    model.len_rhs = 4
    model.len_alg = 7
    model.len_rhs_and_alg = 11
    variables = [
        FakeVariable("negative differential one", 2.0, 0.1),
        FakeVariable("negative differential two", 3.0, 0.2),
        FakeVariable("negative algebraic prefix", 4.0, 0.3),
        FakeVariable(_NEGATIVE_JTOT, 5.0, 0.4),
    ]
    slices = [slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 11)]
    model.y_slices = {variable: [part] for variable, part in zip(variables, slices, strict=True)}

    rhs_one = FakeEquation(lambda y: y[:2, 0], size=2, name=variables[0].name)
    rhs_two = FakeEquation(lambda y: y[2:4, 0], size=2, name=variables[1].name)
    prefix = FakeEquation(lambda y: y[4:6, 0], size=2, name=variables[2].name)

    def jtot_residual(y):
        # g_jtot = jtot - sum(a_j)/a, using nonzero main/SEI/plating/crack terms.
        return 0.5 * y[6:11, 0] - 0.2 * y[0, 0] - 0.3

    jtot = FakeEquation(jtot_residual, size=5, name=_NEGATIVE_JTOT)
    model.rhs = {variables[0].name: rhs_one, variables[1].name: rhs_two}
    model.algebraic = {variables[2].name: prefix, variables[3].name: jtot}
    model.concatenated_rhs = FakeEquation(
        lambda y: y[:4, 0], size=4, children=[rhs_one, rhs_two], name="numpy_concatenation"
    )
    model.concatenated_algebraic = CorrectedTrialExpression(
        lambda y: np.concatenate((y[4:6, 0], jtot_residual(y))),
        lambda *, t, y, inputs: casadi.vertcat(
            y[4], y[5], 0.5 * y[6:11] - 0.2 * y[0] - 0.3
        ),
        size=7,
        children=[prefix, jtot],
        name="numpy_concatenation",
    )

    trial_y = np.asarray([0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    components = {
        "Negative electrode volumetric interfacial current density [A.m-3]":
            lambda y: y[6:11] + 0.4 * y[0],
        "Negative electrode SEI volumetric interfacial current density [A.m-3]":
            lambda y: np.full(5, 0.2),
        "Negative electrode lithium plating volumetric interfacial current density [A.m-3]":
            lambda y: np.full(5, 0.1),
        "Negative electrode SEI on cracks volumetric interfacial current density [A.m-3]":
            lambda y: np.full(5, 0.3),
        "Negative electrode surface area to volume ratio [m-1]":
            lambda y: np.full(5, 2.0),
        "Sum of negative electrode volumetric interfacial current densities [A.m-3]":
            lambda y: y[6:11] + 0.4 * y[0] + 0.6,
        _NEGATIVE_JTOT: lambda y: y[6:11],
    }
    values = {}
    for name in NEGATIVE_CURRENT_CORRECTED_TRIAL_VARIABLE_NAMES:
        if name in components:
            value = components[name]
        elif name == "Negative electrode interfacial current density [A.m-2]":
            value = lambda y: y[6:11] - 0.15
        elif name == "Negative electrode SEI interfacial current density [A.m-2]":
            value = lambda y: np.full(5, -0.2)
        elif name == "Negative electrode lithium plating interfacial current density [A.m-2]":
            value = lambda y: np.full(5, -0.1)
        elif name == "Negative electrode SEI on cracks interfacial current density [A.m-2]":
            value = lambda y: np.full(5, -0.3)
        else:
            value = lambda y: np.full(5, 0.125)
        values[name] = FakeEquation(lambda y, fn=value: fn(y[:, 0]))
    model.variables = values
    model.get_processed_variable_or_event = values.__getitem__
    model.trial_y = trial_y
    return model


def _corrected_trial_context(model, trial_y=None):
    trial_y = model.trial_y if trial_y is None else np.asarray(trial_y, dtype=np.float64)
    context = _context(model, np.full(11, 99.0))
    context["raw_solution"]["t"]["last_value"] = 777.0
    context["native_corrected_trial"] = {
        "status": "captured",
        "qualified": True,
        "capture_status": "captured",
        "kind": "idas_lte_corrected_trial",
        "schema_version": 1,
        "solve_call_id": 1189,
        "captured_solve_call_id": 1189,
        "native_terminal_flag": 0,
        "terminal_flag": 0,
        "solution_flag": -3,
        "terminal_error_test_failure": False,
        "physical_acceptance_checked": False,
        "source_semantics": "nls_converged_lte_rejected_corrected_trial",
        "state_count": len(trial_y),
        "trial_time": 12.5,
        "step_size": 1e-8,
        "order": 1,
        "ck": 0.5,
        "trial_y": trial_y.tolist(),
        "trial_yp": (trial_y * 0.01).tolist(),
        "nonfinite_counts": {"trial_y": 0, "trial_yp": 0, "trial_time": 0,
                             "step_size": 0, "ck": 0},
    }
    return context


def test_negative_current_audit_uses_same_call_corrected_trial_and_full_state_casadi_jacobian(
    monkeypatch,
):
    casadi = pytest.importorskip("casadi")
    monkeypatch.setitem(
        sys.modules, "pybamm", SimpleNamespace(__version__="26.4.3", Scalar=FakeScalar)
    )
    model = _corrected_trial_model(casadi)
    context = _corrected_trial_context(model)
    raw_return = list(context["raw_solution"]["y"]["last_state"]["raw_scaled_values"])

    result = audit_negative_current_corrected_trial(
        model, context, inputs={"Current function [A]": 0.0}
    )

    assert result["schema"] == "joule_mj1_negative_current_corrected_trial_audit.v1"
    assert result["status"] == "negative_current_corrected_trial_audited"
    assert result["point"]["kind"] == "idas_lte_corrected_trial"
    assert result["point"]["solve_call_id"] == 1189
    assert result["point"]["trial_time_s"] == 12.5
    assert result["point"]["state_count"] == 11
    assert result["point"]["state_coordinates"] == "raw_scaled_y_trial"
    assert result["model_metadata_gate"]["passed"] is True
    assert result["model_metadata_gate"]["state_count"] == 11
    assert result["model_metadata_gate"]["differential_state_count"] == 4
    assert result["model_metadata_gate"]["algebraic_state_count"] == 7

    closure = result["negative_current"]["jtot_closure"]
    assert closure["state_indices"] == [6, 7, 8, 9, 10]
    assert closure["g_row_indices"] == [2, 3, 4, 5, 6]
    assert closure["g_row_values"]["values"] == pytest.approx(
        closure["jtot_minus_sum_over_area"]["values"]
    )
    assert closure["jtot_minus_sum_over_area"]["values"] == pytest.approx(
        closure["jtot_minus_component_sum_over_area"]["values"]
    )
    assert closure["model_sum_minus_registered_component_sum"]["max_abs"] == pytest.approx(0.0)

    jacobian = result["negative_current"]["jtot_local_jacobian"]
    assert jacobian["shape"] == [5, 11]
    assert jacobian["state_indices"] == [6, 7, 8, 9, 10]
    assert jacobian["g_row_indices"] == [2, 3, 4, 5, 6]
    expected = np.zeros((5, 11))
    expected[:, 0] = -0.2
    expected[np.arange(5), np.arange(6, 11)] = 0.5
    np.testing.assert_allclose(jacobian["values"], expected)
    assert jacobian["coordinates"] == "d(g_jtot)/d(raw_scaled_y_all_states)"
    assert jacobian["matrix_semantics"] == "selected algebraic rows; not IDA full Newton matrix"

    assert model.concatenated_algebraic.calls[0][0] == 12.5
    np.testing.assert_array_equal(
        model.concatenated_algebraic.calls[0][1][:, 0], model.trial_y
    )
    assert context["raw_solution"]["t"]["last_value"] == 777.0
    assert context["raw_solution"]["y"]["last_state"]["raw_scaled_values"] == raw_return
    assert result["physical_acceptance_evaluated"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda context: context["model"].update(y_slices_truncated=True), "truncated"),
        (lambda context: context["model"]["y_slices"][0]["scale"].update(value=999.0), "metadata"),
        (lambda context: context["model"]["y_slices"][0]["reference"].update(value=999.0), "metadata"),
        (lambda context: context["model"]["y_slices"].reverse(), "metadata"),
        (lambda context: context["native_corrected_trial"].update(qualified=False), "qualified"),
        (lambda context: context["native_corrected_trial"].update(captured_solve_call_id=7), "same-call"),
        (lambda context: context["native_corrected_trial"].update(trial_time=float("nan")), "time"),
        (lambda context: context["native_corrected_trial"].update(trial_y=[1.0, 2.0]), "state count"),
        (lambda context: context["native_corrected_trial"].update(trial_y=[np.nan] + context["native_corrected_trial"]["trial_y"][1:]), "non-finite"),
    ],
)
def test_negative_current_audit_rejects_unqualified_or_mismatched_trial_before_evaluation(
    monkeypatch, mutate, message
):
    casadi = pytest.importorskip("casadi")
    monkeypatch.setitem(
        sys.modules, "pybamm", SimpleNamespace(__version__="26.4.3", Scalar=FakeScalar)
    )
    model = _corrected_trial_model(casadi)
    context = _corrected_trial_context(model)
    mutate(context)

    with pytest.raises(ValueError, match=message):
        audit_negative_current_corrected_trial(model, context, inputs={})

    assert model.concatenated_algebraic.calls == []


def test_negative_current_audit_validates_equation_rows_before_algebraic_evaluation(monkeypatch):
    casadi = pytest.importorskip("casadi")
    monkeypatch.setitem(
        sys.modules, "pybamm", SimpleNamespace(__version__="26.4.3", Scalar=FakeScalar)
    )
    model = _corrected_trial_model(casadi)
    model.concatenated_algebraic.children.reverse()
    context = _corrected_trial_context(model)

    with pytest.raises(ValueError, match="disagrees with concatenated row order"):
        audit_negative_current_corrected_trial(model, context, inputs={})

    assert model.concatenated_algebraic.calls == []


def test_negative_current_audit_rejects_missing_or_nonfinite_required_variables(monkeypatch):
    casadi = pytest.importorskip("casadi")
    monkeypatch.setitem(
        sys.modules, "pybamm", SimpleNamespace(__version__="26.4.3", Scalar=FakeScalar)
    )
    model = _corrected_trial_model(casadi)
    context = _corrected_trial_context(model)
    del model.variables["Negative electrode SEI film overpotential [V]"]
    with pytest.raises(ValueError, match="SEI film overpotential.*unavailable"):
        audit_negative_current_corrected_trial(model, context, inputs={})

    model = _corrected_trial_model(casadi)
    context = _corrected_trial_context(model)
    model.variables["Negative electrode SEI film overpotential [V]"] = FakeEquation(
        lambda y: np.asarray([np.nan])
    )
    with pytest.raises(ValueError, match="SEI film overpotential.*non-finite"):
        audit_negative_current_corrected_trial(model, context, inputs={})


def test_positive_current_audit_rejects_differential_state_count_change():
    baseline, candidate, context = _positive_current_failure_case()
    candidate.len_rhs = 119
    candidate.len_alg = 61

    with pytest.raises(ValueError, match="differential state count"):
        audit_positive_current_candidate(
            baseline_model=baseline,
            candidate_model=candidate,
            failure_context=context,
            inputs={},
            pybamm_module=FakePybamm,
        )


def test_positive_current_audit_rejects_deleted_state_in_differential_partition():
    baseline, candidate, context = _positive_current_failure_case()
    for variable, slices in baseline.y_slices.items():
        if variable.name == "positive differential":
            slices[0] = slice(60, 115)
        elif variable.name == _POSITIVE_JTOT:
            slices[0] = slice(115, 120)
        elif variable.name == "positive algebraic":
            slices[0] = slice(140, 185)
    context["model"] = _model(baseline, FakePybamm)

    with pytest.raises(ValueError, match="must be algebraic"):
        audit_positive_current_candidate(
            baseline_model=baseline,
            candidate_model=candidate,
            failure_context=context,
            inputs={},
            pybamm_module=FakePybamm,
        )


def test_positive_current_audit_rejects_retained_equation_dependency_on_deleted_state():
    baseline, candidate, context = _positive_current_failure_case()
    retained = baseline.rhs["negative differential"]
    retained.dependencies.append(FakeStateVector(slice(140, 145)))

    with pytest.raises(ValueError, match="depends on removed positive jtot"):
        audit_positive_current_candidate(
            baseline_model=baseline,
            candidate_model=candidate,
            failure_context=context,
            inputs={},
            pybamm_module=FakePybamm,
        )


def test_positive_current_audit_rejects_concat_children_out_of_y_slice_order():
    baseline, candidate, context = _positive_current_failure_case()
    candidate.concatenated_rhs.children.reverse()

    with pytest.raises(ValueError, match="disagrees with concatenated row order"):
        audit_positive_current_candidate(
            baseline_model=baseline,
            candidate_model=candidate,
            failure_context=context,
            inputs={},
            pybamm_module=FakePybamm,
        )


def test_positive_current_audit_reports_descriptive_nonzero_equation_difference():
    baseline, candidate, context = _positive_current_failure_case()
    candidate.concatenated_algebraic.value = lambda y: y[120:, 0] + 11

    result = audit_positive_current_candidate(
        baseline_model=baseline,
        candidate_model=candidate,
        failure_context=context,
        inputs={},
        pybamm_module=FakePybamm,
    )

    comparison = result["retained_algebraic_comparison"]
    assert comparison["exact"] is False
    assert comparison["max_abs_difference"] == 1.0
    assert result["candidate_equivalence_established"] is False
    assert result["complete_rpt_claimed"] is False


def _with_returned_yp(context, values, *, shape=(4,), layout="(t, n_states)"):
    context["raw_solution"]["t"].update(
        available=True, supported=True,
        shape=[1], dtype="float64", size=1, numeric_dtype=True,
        sample_scope="last_up_to_8_native_returned_samples",
        tail_values=[12.5], tail_hex=[float(12.5).hex()],
    )
    context["raw_solution"]["y"].update(
        available=True, supported=True, shape=list(shape), dtype="float64",
        size=4, numeric_dtype=True,
    )
    context["raw_solution"]["yp"] = {
        "available": True,
        "supported": True,
        "shape": list(shape),
        "dtype": "float64",
        "size": 4,
        "numeric_dtype": True,
        "last_state": {
            "layout": layout,
            "sample_scope": "one_returned_last_time_row",
            "raw_scaled_values": list(values),
            "finite_count": len(values),
            "nonfinite_count": 0,
        },
    }
    return context


def _returned_residual_case(casadi, mass_matrix):
    model = _precision_model(casadi)
    model.mass_matrix = SimpleNamespace(entries=mass_matrix)
    context = _with_returned_yp(_context(model), [0.5, 1.0, 7.0, 11.0])
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)
    return model, context, inputs, reference


_PRECISION_BASE_NODES = (
    {
        "node_index": 0, "sto": 0.3191147539634491,
        "oracle_binary_coefficients_v": "0.120708272571547525255919768313384371154332668775333279502214670927675026258664640210439711",
        "casadi_scalar_v": 0.12070827257143887,
    },
    {
        "node_index": 1, "sto": 0.3275320518581188,
        "oracle_binary_coefficients_v": "0.120309318988935534073021289604634001653731970151894280352652611309241856323823378796522931",
        "casadi_scalar_v": 0.12030931898900782,
    },
    {
        "node_index": 2, "sto": 0.3461228202798769,
        "oracle_binary_coefficients_v": "0.119578984734917921806444190028258095594988041104447556578627006317678768123274578705398826",
        "casadi_scalar_v": 0.11957898473496002,
    },
    {
        "node_index": 3, "sto": 0.3779192961090682,
        "oracle_binary_coefficients_v": "0.118664100590850224995386697962785052103115039325799143748762466580519050163691260611111907",
        "casadi_scalar_v": 0.1186641005907534,
    },
    {
        "node_index": 4, "sto": 0.4120450966808555,
        "oracle_binary_coefficients_v": "0.117639381343953769794009953973292858147373538085984695376206833213567323464523792927955735",
        "casadi_scalar_v": 0.11763938134422257,
    },
)


def _precision_model(casadi):
    model = FakeModel()
    model.concatenated_rhs = FakeExpression(
        [13.5, 6.0],
        casadi_builder=lambda *, t, y, inputs: casadi.vertcat(
            y[0] + t, y[1] * inputs["Current function [A]"]
        ),
    )
    model.concatenated_algebraic = FakeExpression(
        [7.0, 3.0],
        casadi_builder=lambda *, t, y, inputs: casadi.vertcat(
            y[2] + y[3], inputs["Current function [A]"]
        ),
    )
    model.concatenated_algebraic.jacobian_expression = FakeExpression(
        [[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 3.0]]
    )
    surface_concentration = [11.0, 12.0, 13.0, 14.0, 15.0]
    sto = [node["sto"] for node in _PRECISION_BASE_NODES]
    ocp = [node["casadi_scalar_v"] for node in _PRECISION_BASE_NODES]
    model.variables = {
        PRECISION_VARIABLE_NAMES[0]: FakeExpression(
            np.asarray(surface_concentration).reshape((-1, 1)),
            casadi_builder=lambda *, t, y, inputs: casadi.vertcat(
                *surface_concentration
            ),
        ),
        PRECISION_VARIABLE_NAMES[1]: FakeExpression(
            np.asarray(sto).reshape((-1, 1)),
            casadi_builder=lambda *, t, y, inputs: casadi.vertcat(*sto),
        ),
        PRECISION_VARIABLE_NAMES[2]: FakeExpression(
            np.asarray(ocp).reshape((-1, 1)),
            casadi_builder=lambda *, t, y, inputs: casadi.vertcat(*ocp),
        ),
    }
    return model


def _reference_equations(model, context, inputs):
    report = audit_native_return_state(
        model=model,
        failure_context=context,
        inputs=inputs,
        variable_names=PRECISION_VARIABLE_NAMES,
        pybamm_module=FakePybamm,
    )
    return {
        "schema": report["schema"],
        "status": report["status"],
        "pybamm_version": report["pybamm_version"],
        "native_returned_time_s": report["native_returned_time_s"],
        "state_count": report["state_count"],
        "inputs": report["inputs"],
        "rhs": report["rhs"],
        "algebraic": report["algebraic"],
        "variables": [report["variables"][0]],
    }


def _precision_reference():
    return {
        "scalar_expression_check": {
            "kind": "registered_ocp_scalar_expression_precision_check",
            "versions": {"pybamm": "26.4.3", "casadi": "3.7.2"},
            "source_path": "configs/cell_specs/lg_mj1_spec.py",
            "source_sha256": "4050711abdc0eb02070724551bfe65c72e0468b01c6e60bd84386a21ece49e4e",
            "base_nodes": list(_PRECISION_BASE_NODES),
        }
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
    assert result["ode_residual"]["reason"] == "native_yp_not_saved"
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


def test_casadi_backend_compares_same_saved_row_once_after_exact_reference_gate():
    casadi = pytest.importorskip("casadi")

    class CountingCasadi:
        MX = casadi.MX

        def __init__(self):
            self.function_calls = 0

        def __getattr__(self, name):
            return getattr(casadi, name)

        def Function(self, *args, **kwargs):
            function = casadi.Function(*args, **kwargs)

            def evaluate_once(*values):
                self.function_calls += 1
                return function(*values)

            return evaluate_once

    ca = CountingCasadi()
    model = _precision_model(casadi)
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)
    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=ca,
    )

    assert result["status"] == "casadi_expressions_evaluated"
    assert result["reference_comparison"]["matched"] is True
    assert result["casadi_expression_backend_evaluated"] is True
    assert result["native_backend_evaluated"] is False
    assert ca.function_calls == 1
    assert result["casadi_function_bindings"]["ordered_inputs"] == [
        "t", "y", "Current function [A]"
    ]
    assert result["casadi_function_bindings"]["state_perturbation"] == 0.0
    assert result["casadi_function_bindings"]["named_inputs"] == [{
        "name": "Current function [A]",
        "symbol": "failure_audit_input_0",
        "value": 3.0,
    }]
    assert result["comparisons"]["rhs"]["symbol"]["values"] == [13.5, 6.0]
    assert result["comparisons"]["rhs"]["casadi"]["values"] == [13.5, 6.0]
    assert result["comparisons"]["rhs"]["symbol"]["finite"] is True
    assert result["comparisons"]["rhs"]["casadi"]["finite"] is True
    assert result["comparisons"]["rhs"]["difference_casadi_minus_symbol"]["values"] == [0.0, 0.0]
    assert result["casadi_version_matches_scalar_reference"] is True
    assert result["precision_comparison"]["available"] is True
    assert all(node["symbol_sto_exact_match"] for node in result["precision_comparison"]["nodes"])
    assert all(node["casadi_sto_exact_match"] for node in result["precision_comparison"]["nodes"])
    assert all(node["reference_casadi_version"] == "3.7.2"
               for node in result["precision_comparison"]["nodes"])
    assert all(node["difference_qualification"] == "same_sto_input" for node in result["precision_comparison"]["nodes"])
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert result["source_matched"] is False
    assert result["ode_residual"]["available"] is False
    assert result["full_dae_residual"]["available"] is False
    json.dumps(result, allow_nan=False)


def test_casadi_backend_is_skipped_when_saved_row_reference_differs():
    casadi = pytest.importorskip("casadi")
    model = _precision_model(casadi)
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)
    reference["rhs"]["values"][0] = np.nextafter(13.5, np.inf)

    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert result["status"] == "reference_mismatch"
    assert result["reference_comparison"]["matched"] is False
    assert result["casadi_expression_backend_evaluated"] is False
    assert model.concatenated_rhs.casadi_conversion_calls == 0


def test_precision_comparison_marks_ulp_sto_shift_as_input_difference():
    casadi = pytest.importorskip("casadi")
    inputs = {"Current function [A]": 3.0}
    reference_model = _precision_model(casadi)
    context = _context(reference_model)
    reference = _reference_equations(reference_model, context, inputs)

    model = _precision_model(casadi)
    reference_sto = _PRECISION_BASE_NODES[2]["sto"]
    model.variables[PRECISION_VARIABLE_NAMES[1]].values[2, 0] = np.nextafter(reference_sto, np.inf)
    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    node = result["precision_comparison"]["nodes"][2]
    assert result["casadi_expression_backend_evaluated"] is True
    assert node["symbol_sto_exact_match"] is False
    assert node["symbol_sto_minus_reference_sto"] != "0"
    assert node["symbol_difference_qualification"] == "includes_sto_input_difference"
    assert node["casadi_minus_oracle_v"] is not None


def test_precision_comparison_qualifies_casadi_sto_ulp_shift_separately():
    casadi = pytest.importorskip("casadi")
    model = _precision_model(casadi)
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)
    casadi_sto = [node["sto"] for node in _PRECISION_BASE_NODES]
    casadi_sto[2] = np.nextafter(casadi_sto[2], np.inf)
    model.variables[PRECISION_VARIABLE_NAMES[1]].casadi_builder = (
        lambda *, t, y, inputs: casadi.vertcat(*casadi_sto)
    )

    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    node = result["precision_comparison"]["nodes"][2]
    assert node["symbol_sto_exact_match"] is True
    assert node["casadi_sto_exact_match"] is False
    assert node["casadi_sto_minus_reference_sto"] != "0"
    assert node["symbol_difference_qualification"] == "same_sto_input"
    assert node["casadi_difference_qualification"] == "includes_sto_input_difference"
    assert node["difference_qualification"] == "includes_sto_input_difference"


def test_precision_backend_missing_required_variable_does_not_evaluate_casadi():
    casadi = pytest.importorskip("casadi")
    model = _precision_model(casadi)
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)
    del model.variables[PRECISION_VARIABLE_NAMES[2]]

    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert result["status"] == "required_variable_unavailable"
    assert result["casadi_expression_backend_evaluated"] is False
    assert result["comparisons"][PRECISION_VARIABLE_NAMES[2]]["available"] is False
    assert model.concatenated_rhs.casadi_conversion_calls == 0


def test_unsupported_casadi_conversion_is_unavailable_not_a_pass():
    casadi = pytest.importorskip("casadi")
    model = _precision_model(casadi)
    model.variables[PRECISION_VARIABLE_NAMES[2]].casadi_builder = None
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)

    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert result["status"] == "casadi_backend_unavailable"
    assert result["backend_error"]["expression"] == PRECISION_VARIABLE_NAMES[2]
    assert result["casadi_expression_backend_evaluated"] is False
    assert result["native_backend_evaluated"] is False
    assert result["comparisons"]["rhs"]["available"] is False
    assert result["verdict_emitted"] is False


@pytest.mark.parametrize("issue", ["shape", "nonfinite"])
def test_unavailable_expression_comparison_is_not_reported_as_completed(issue):
    casadi = pytest.importorskip("casadi")
    model = _precision_model(casadi)
    if issue == "shape":
        values = [12.0, 13.0, 14.0, 15.0]
        model.variables[PRECISION_VARIABLE_NAMES[0]].casadi_builder = (
            lambda *, t, y, inputs: casadi.vertcat(*values)
        )
    else:
        values = [11.0, 12.0, np.inf, 14.0, 15.0]
        model.variables[PRECISION_VARIABLE_NAMES[0]].casadi_builder = (
            lambda *, t, y, inputs: casadi.vertcat(*values)
        )
    context = _context(model)
    inputs = {"Current function [A]": 3.0}
    reference = _reference_equations(model, context, inputs)

    result = audit_native_expression_backends(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    surface = result["comparisons"][PRECISION_VARIABLE_NAMES[0]]
    assert surface["available"] is False
    assert result["status"] == "casadi_comparison_incomplete"
    assert result["casadi_expression_backend_evaluated"] is True
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False


def test_returned_residuals_use_full_mass_matrix_times_yp_for_both_backends():
    casadi = pytest.importorskip("casadi")
    dense_mass = np.asarray([
        [2.0, 1.0, 0.0, 3.0],
        [0.0, 4.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ])
    model, context, inputs, reference = _returned_residual_case(casadi, dense_mass)
    original_context = copy.deepcopy(context)

    dense = audit_native_returned_residuals(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert dense["status"] == "returned_residuals_evaluated"
    assert dense["point"]["point_unmodified"] is True
    assert dense["operations"] == {
        "integration_count": 0,
        "initial_condition_solve_count": 0,
        "algebraic_solve_count": 0,
    }
    assert dense["mass_matrix"]["shape"] == [4, 4]
    assert dense["mass_matrix"]["nnz"] == 5
    assert dense["mass_matrix"]["algebraic_bottom_rows_zero"] is True
    assert dense["mass_matrix_times_yp"]["values"] == [35.0, 18.0, 0.0, 0.0]
    for backend in ("symbol", "casadi"):
        residuals = dense["backend_residuals"][backend]
        assert residuals["differential_residual"]["values"] == [21.5, 12.0]
        assert residuals["algebraic_residual"]["values"] == [7.0, 3.0]
        assert residuals["custom_static_F"]["values"] == [21.5, 12.0, 7.0, 3.0]
    assert dense["expression_backend_audit"]["casadi_function_evaluation_count"] == 1
    for stage in (
        dense["expression_backend_audit"],
        dense["expression_backend_audit"]["symbol_audit"],
    ):
        for key in ("ode_residual", "full_dae_residual"):
            assert stage[key]["available"] is False
            assert stage[key]["reason"] == "expression_backend_does_not_compute_residuals"
            assert "returned yp" in stage[key]["detail"]
            assert "native_yp_not_saved" not in stage[key]["reason"]
    assert dense["native_ida_weighted_residual"]["available"] is False
    assert dense["native_backend_evaluated"] is False
    assert dense["atol_comparison_performed"] is False
    assert dense["physical_acceptance_evaluated"] is False
    assert dense["parameter_truth_available"] is False
    assert dense["verdict_emitted"] is False
    assert dense["source_matched"] is False
    json.dumps(dense, allow_nan=False)

    scipy_sparse = pytest.importorskip("scipy.sparse")
    model, context, inputs, reference = _returned_residual_case(
        casadi, scipy_sparse.csr_matrix(dense_mass)
    )
    sparse = audit_native_returned_residuals(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )
    assert sparse["mass_matrix"]["representation"] == "sparse"
    assert sparse["mass_matrix"]["fingerprint_sha256"] == dense["mass_matrix"]["fingerprint_sha256"]
    assert sparse["mass_matrix_times_yp"]["values"] == dense["mass_matrix_times_yp"]["values"]
    assert sparse["backend_residuals"] == dense["backend_residuals"]
    assert context == original_context


@pytest.mark.parametrize(
    "issue, message",
    [
        ("missing", "yp"),
        ("nonfinite", "finite"),
        ("wrong_n", "state count"),
        ("wrong_shape", "shape"),
        ("wrong_layout", "layout"),
        ("time_shape", "time"),
        ("algebraic_mass", "algebraic"),
        ("mass_shape", "mass matrix"),
        ("mass_nonfinite", "finite"),
    ],
)
def test_returned_residual_audit_rejects_unqualified_yp_or_mass_matrix(issue, message):
    casadi = pytest.importorskip("casadi")
    mass = np.diag([2.0, 3.0, 0.0, 0.0])
    model, context, inputs, reference = _returned_residual_case(casadi, mass)
    if issue == "missing":
        del context["raw_solution"]["yp"]
    elif issue == "nonfinite":
        context["raw_solution"]["yp"]["last_state"]["raw_scaled_values"][1] = None
    elif issue == "wrong_n":
        context["raw_solution"]["yp"]["last_state"]["raw_scaled_values"] = [1.0, 2.0, 3.0]
    elif issue == "wrong_shape":
        context["raw_solution"]["yp"]["shape"] = [1, 4]
    elif issue == "wrong_layout":
        context["raw_solution"]["yp"]["last_state"]["layout"] = "(n_states, t)"
    elif issue == "time_shape":
        context["raw_solution"]["t"]["shape"] = [2]
        context["raw_solution"]["t"]["size"] = 2
    elif issue == "algebraic_mass":
        mass[2, 0] = 1.0
    elif issue == "mass_shape":
        model.mass_matrix.entries = np.zeros((3, 4))
    elif issue == "mass_nonfinite":
        mass[0, 0] = np.inf

    with pytest.raises(ValueError, match=message):
        audit_native_returned_residuals(
            model=model,
            failure_context=context,
            inputs=inputs,
            reference_equations=reference,
            scalar_precision_reference=_precision_reference(),
            pybamm_module=FakePybamm,
            casadi_module=casadi,
        )


def test_incomplete_reference_comparison_never_marks_returned_residuals_complete():
    casadi = pytest.importorskip("casadi")
    mass = np.diag([2.0, 3.0, 0.0, 0.0])
    model, context, inputs, reference = _returned_residual_case(casadi, mass)
    reference["rhs"]["values"][0] = np.nextafter(13.5, np.inf)

    result = audit_native_returned_residuals(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert result["status"] == "returned_residuals_incomplete"
    assert result["expression_backend_audit"]["status"] == "reference_mismatch"
    assert result["backend_residuals"]["symbol"]["available"] is False
    assert result["backend_residuals"]["casadi"]["available"] is False


@pytest.mark.parametrize("overflow_case", ["mass_product", "residual_difference"])
def test_nonfinite_mass_product_or_difference_never_marks_returned_residuals_complete(
    overflow_case,
):
    casadi = pytest.importorskip("casadi")
    mass = np.zeros((4, 4))
    mass[0, 0] = 1e308
    model, context, inputs, _ = _returned_residual_case(casadi, mass)
    if overflow_case == "mass_product":
        context["raw_solution"]["yp"]["last_state"]["raw_scaled_values"][0] = 2.0
    else:
        context["raw_solution"]["yp"]["last_state"]["raw_scaled_values"][0] = 1.0
        model.concatenated_rhs.values = [-1e308, 6.0]
        model.concatenated_rhs.casadi_builder = (
            lambda *, t, y, inputs: casadi.vertcat(-1e308, 6.0)
        )
    reference = _reference_equations(model, context, inputs)

    result = audit_native_returned_residuals(
        model=model,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )

    assert result["status"] == "returned_residuals_incomplete"
    assert result["expression_backend_audit"]["status"] == "casadi_expressions_evaluated"
    assert result["native_ida_weighted_residual"]["available"] is False
    assert result["backend_residuals"]["symbol"]["custom_static_F"]["nonfinite_count"] > 0
    assert result["backend_residuals"]["casadi"]["custom_static_F"]["nonfinite_count"] > 0


def _ocp_candidate_case(casadi):
    baseline, context, inputs, reference_equations = _returned_residual_case(
        casadi, np.diag([2.0, 3.0, 0.0, 0.0])
    )
    reference = audit_native_returned_residuals(
        model=baseline,
        failure_context=context,
        inputs=inputs,
        reference_equations=reference_equations,
        scalar_precision_reference=_precision_reference(),
        pybamm_module=FakePybamm,
        casadi_module=casadi,
    )
    candidate = copy.deepcopy(baseline)
    candidate.concatenated_algebraic.values = [7.25, 3.0]
    candidate.concatenated_algebraic.casadi_builder = (
        lambda *, t, y, inputs: casadi.vertcat(y[2] + 0.5 * y[3] + 0.25, inputs["Current function [A]"])
    )
    ocp_name = PRECISION_VARIABLE_NAMES[2]
    candidate_ocp = [node["casadi_scalar_v"] + 0.25 for node in _PRECISION_BASE_NODES]
    candidate.variables[ocp_name].values = np.asarray(
        [node["casadi_scalar_v"] + 0.25 for node in _PRECISION_BASE_NODES]
    ).reshape((-1, 1))
    candidate.variables[ocp_name].casadi_builder = (
        lambda *, t, y, inputs: casadi.vertcat(*candidate_ocp)
    )
    return baseline, candidate, context, inputs, reference


def test_static_ocp_candidate_compares_two_models_once_without_mutating_saved_point():
    casadi = pytest.importorskip("casadi")

    class CountingCasadi:
        MX = casadi.MX

        def __init__(self):
            self.function_evaluations = 0

        def __getattr__(self, name):
            return getattr(casadi, name)

        def Function(self, *args, **kwargs):
            function = casadi.Function(*args, **kwargs)

            def evaluate_once(*values):
                self.function_evaluations += 1
                return function(*values)

            return evaluate_once

    ca = CountingCasadi()
    baseline, candidate, context, inputs, reference = _ocp_candidate_case(ca)
    ca.function_evaluations = 0
    original_context = copy.deepcopy(context)
    original_inputs = copy.deepcopy(inputs)

    result = audit_ocp_expression_candidate(
        baseline_model=baseline,
        candidate_model=candidate,
        failure_context=context,
        inputs=inputs,
        reference_returned_residuals=reference,
        pybamm_module=FakePybamm,
        casadi_module=ca,
    )

    assert result["schema"] == "joule_mj1_failure_ocp_candidate_audit.v1"
    assert result["status"] == "ocp_expression_candidate_compared"
    assert result["point"]["point_unmodified"] is True
    assert result["model_metadata_gate"]["passed"] is True
    assert result["mass_matrix"]["baseline_matches_candidate"] is True
    assert result["mass_matrix"]["baseline_matches_reference"] is True
    assert result["casadi_function_evaluation_count"] == {"baseline": 1, "candidate": 1}
    assert ca.function_evaluations == 2
    assert result["comparisons"]["symbol"]["rhs"]["candidate_minus_baseline"]["max_abs"] == 0.0
    assert result["comparisons"]["symbol"]["algebraic"]["candidate_minus_baseline"]["max_abs"] == 0.25
    assert result["comparisons"]["symbol"][PRECISION_VARIABLE_NAMES[2]][
        "candidate_minus_baseline"]["max_abs"] == pytest.approx(0.25)
    assert result["comparisons"]["symbol"]["custom_static_F"][
        "candidate_minus_baseline"]["max_abs"] == 0.25
    jacobian = result["comparisons"]["casadi"]["algebraic_jacobian_block"]
    assert jacobian["shape"] == [2, 2]
    assert jacobian["candidate_minus_baseline"]["max_abs"] == pytest.approx(0.5)
    assert jacobian["coordinates"] == "d(algebraic)/d(raw_scaled_y_alg)"
    assert "not IDA full Newton" in jacobian["matrix_semantics"]
    assert result["native_backend_evaluated"] is False
    assert result["candidate_model_scope_verified"] is False
    assert result["physical_acceptance_evaluated"] is False
    assert result["parameter_truth_available"] is False
    assert result["verdict_emitted"] is False
    assert context == original_context
    assert inputs == original_inputs
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "mismatch",
    ["baseline", "metadata", "candidate_mass", "reference_mass", "missing_variable", "nonfinite"],
)
def test_static_ocp_candidate_rejects_reference_or_model_mismatches(mismatch):
    casadi = pytest.importorskip("casadi")
    baseline, candidate, context, inputs, reference = _ocp_candidate_case(casadi)
    if mismatch == "baseline":
        baseline.concatenated_rhs.values[0] = np.nextafter(13.5, np.inf)
    elif mismatch == "metadata":
        candidate.alg_variable.scale = 2.0
    elif mismatch == "candidate_mass":
        candidate.mass_matrix.entries[0, 0] = 4.0
    elif mismatch == "reference_mass":
        reference["mass_matrix"]["fingerprint_sha256"] = "0" * 64
    elif mismatch == "missing_variable":
        del candidate.variables[PRECISION_VARIABLE_NAMES[2]]
    else:
        candidate.variables[PRECISION_VARIABLE_NAMES[2]].values[0, 0] = np.inf

    with pytest.raises(ValueError):
        audit_ocp_expression_candidate(
            baseline_model=baseline,
            candidate_model=candidate,
            failure_context=context,
            inputs=inputs,
            reference_returned_residuals=reference,
            pybamm_module=FakePybamm,
            casadi_module=casadi,
        )
