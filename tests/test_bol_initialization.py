import numpy as np
import pytest
from types import SimpleNamespace

from degradation.initialization import (
    CasadiSafeMj1BolRunner,
    ConstantVoltageLeg,
    LegExecution,
    BolInitializationError,
    build_bol_conditioning_plan,
    decode_mj1_intrinsic_sample,
    execute_bol_initialization,
    integrate_leg_capacity_ah,
    capacity_state_delta_ah,
    leg_experiment_string,
    require_leg_completion,
)
from degradation.simulator import ProtocolConfig


def test_bol_plan_uses_the_sample_effective_capacity_not_a_fixed_nominal_capacity():
    plan = build_bol_conditioning_plan(3.2)
    anchor, charge, discharge = plan.legs

    assert anchor.direction == "discharge"
    assert anchor.target_ah is None
    assert anchor.voltage_limit_v == pytest.approx(2.5)
    assert charge.current_a == pytest.approx(1.75)
    assert charge.target_ah == pytest.approx(2.88)
    assert charge.target_soc == pytest.approx(0.9)
    assert discharge.current_a == pytest.approx(-1.75)
    assert discharge.target_ah == pytest.approx(2.56)
    assert discharge.target_soc == pytest.approx(0.1)


def test_voltage_early_termination_cannot_claim_a_coulomb_counted_soc_endpoint():
    plan = build_bol_conditioning_plan(3.2)
    with pytest.raises(BolInitializationError, match="before its coulomb target"):
        require_leg_completion(plan.legs[1], delivered_ah=2.7, voltage_limit_reached=True)
    require_leg_completion(plan.legs[1], delivered_ah=2.88, voltage_limit_reached=False)
    with pytest.raises(BolInitializationError, match="must reach its voltage anchor"):
        require_leg_completion(plan.legs[0], delivered_ah=3.2, voltage_limit_reached=False)
    require_leg_completion(plan.legs[0], delivered_ah=3.2, voltage_limit_reached=True)


def test_default_protocol_does_not_silently_run_the_legacy_bol_rpt_steps():
    protocol = ProtocolConfig()
    assert protocol.bol_steps == []


def _sample():
    return np.array(
        [-13.0, -13.0, -5.0, -5.0, 1.0, 1.0, -3.0, 0.6, 0.6, 0.7, 0.25]
    )


def test_mj1_adapter_decodes_only_the_log_model_coordinates():
    decoded = decode_mj1_intrinsic_sample(_sample())
    assert decoded[0] == pytest.approx(1e-13)
    assert decoded[4:6] == pytest.approx((1.0, 1.0))
    assert decoded[6] == pytest.approx(1e-3)
    assert decoded[-2:] == pytest.approx((0.7, 0.25))
    out_of_support = _sample()
    out_of_support[-1] = 0.1
    assert decode_mj1_intrinsic_sample(out_of_support)[-1] == pytest.approx(0.1)


def test_bol_execution_chains_anchor_and_conditioning_without_degradation_parameters():
    calls = []

    def runner(parameter_values, leg, starting_state):
        calls.append((parameter_values, leg, starting_state))
        delivered = 3.2 if leg.target_ah is None else leg.target_ah
        return LegExecution(
            delivered_ah=delivered,
            voltage_limit_reached=leg.target_ah is None,
            state=f"after_{leg.name}",
        )

    result = execute_bol_initialization(_sample(), runner)
    assert result.effective_capacity_ah == pytest.approx(3.2)
    assert result.final_state == "after_discharge_to_10pct"
    assert [call[1].name for call in calls] == [
        "soc_zero_anchor",
        "charge_to_90pct",
        "discharge_to_10pct",
    ]
    assert calls[0][0]["Initial concentration in negative electrode [mol.m-3]"] > 0
    assert calls[1][2] == "after_soc_zero_anchor"
    assert calls[2][2] == "after_charge_to_90pct"


def test_bol_execution_uses_cv_when_voltage_is_reached_after_eighty_percent():
    calls = []

    def runner(_parameter_values, leg, _starting_state):
        calls.append(leg)
        if leg.name == "soc_zero_anchor":
            return LegExecution(3.2, True, "soc_zero")
        if leg.name == "charge_to_90pct":
            return LegExecution(2.64, True, "after_cc", termination="voltage")
        if leg.name == "charge_cv_to_90pct":
            assert isinstance(leg, ConstantVoltageLeg)
            return LegExecution(
                0.24,
                False,
                "after_cv",
                termination="coulomb_target",
                charge_target_reached=True,
            )
        assert leg.name == "discharge_to_10pct"
        assert leg.target_ah == pytest.approx(2.56)
        return LegExecution(leg.target_ah, False, "after_discharge")

    result = execute_bol_initialization(_sample(), runner)

    assert [leg.name for leg in calls] == [
        "soc_zero_anchor",
        "charge_to_90pct",
        "charge_cv_to_90pct",
        "discharge_to_10pct",
    ]
    assert result.charge_cc_ah == pytest.approx(2.64)
    assert result.charge_cv_ah == pytest.approx(0.24)
    assert result.charge_end_soc == pytest.approx(0.9)
    assert result.reached_90pct is True
    assert result.final_state == "after_discharge"


def test_bol_execution_accepts_cv_current_cutoff_without_claiming_ninety_percent():
    calls = []

    def runner(_parameter_values, leg, _starting_state):
        calls.append(leg)
        if leg.name == "soc_zero_anchor":
            return LegExecution(3.2, True, "soc_zero")
        if leg.name == "charge_to_90pct":
            return LegExecution(2.64, True, "after_cc", termination="voltage")
        if leg.name == "charge_cv_to_90pct":
            return LegExecution(
                0.10,
                False,
                "after_cv",
                termination="current_cutoff",
                current_limit_reached=True,
            )
        assert leg.target_ah == pytest.approx(2.42)
        return LegExecution(leg.target_ah, False, "after_discharge")

    result = execute_bol_initialization(_sample(), runner)

    assert result.charge_end_soc == pytest.approx(2.74 / 3.2)
    assert result.reached_90pct is False
    assert result.charge_termination == "current_cutoff_before_90pct"
    assert calls[-1].target_ah == pytest.approx(2.42)


def test_named_cv_target_accepts_only_the_pybamm_event_residual():
    def runner(_parameter_values, leg, _starting_state):
        if leg.name == "soc_zero_anchor":
            return LegExecution(3.2, True, "soc_zero")
        if leg.name == "charge_to_90pct":
            return LegExecution(2.64, True, "after_cc")
        if leg.name == "charge_cv_to_90pct":
            return LegExecution(
                0.23999,
                False,
                "after_cv",
                charge_target_reached=True,
            )
        return LegExecution(leg.target_ah, False, "after_discharge")

    result = execute_bol_initialization(_sample(), runner)

    assert result.reached_90pct is True
    assert result.charge_end_soc == pytest.approx((2.64 + 0.23999) / 3.2)


def test_named_cv_target_cannot_hide_a_material_coulomb_shortfall():
    def runner(_parameter_values, leg, _starting_state):
        if leg.name == "soc_zero_anchor":
            return LegExecution(3.2, True, "soc_zero")
        if leg.name == "charge_to_90pct":
            return LegExecution(2.64, True, "after_cc")
        return LegExecution(0.23, False, "after_cv", charge_target_reached=True)

    with pytest.raises(BolInitializationError, match="before 90% SOC"):
        execute_bol_initialization(_sample(), runner)


def test_bol_execution_stops_when_charge_hits_voltage_before_eighty_percent():
    calls = []

    def runner(_parameter_values, leg, _starting_state):
        calls.append(leg.name)
        if leg.name == "soc_zero_anchor":
            return LegExecution(3.2, True, "soc_zero")
        return LegExecution(2.0, True, "invalid_charge")

    with pytest.raises(BolInitializationError, match="before 80% SOC"):
        execute_bol_initialization(_sample(), runner)
    assert calls == ["soc_zero_anchor", "charge_to_90pct"]


def test_casadi_runner_uses_author_consistent_mesh_solver_and_leg_strings():
    plan = build_bol_conditioning_plan(3.2)
    runner = CasadiSafeMj1BolRunner()
    assert runner.rtol == runner.atol == pytest.approx(1e-3)
    assert runner.var_pts == {"x_n": 20, "x_s": 10, "x_p": 20, "r_n": 20, "r_p": 20}
    assert leg_experiment_string(plan.legs[0]) == "Discharge at 1.75 A until 2.5 V"
    assert leg_experiment_string(plan.legs[1]) == (
        "Charge at 1.75 A for 1.64571428571429 hours or until 4.2 V"
    )


def test_casadi_runner_capacity_integral_is_unsigned_and_voltage_anchor_is_strict():
    assert integrate_leg_capacity_ah([0, 1800, 3600], [-1.75, -1.75, -1.75]) == pytest.approx(1.75)
    plan = build_bol_conditioning_plan(3.2)
    runner = CasadiSafeMj1BolRunner()
    assert runner.voltage_limit_reached(plan.legs[0], 2.5) is True
    assert runner.voltage_limit_reached(plan.legs[0], 2.500001) is False
    assert runner.voltage_limit_reached(plan.legs[1], 4.2) is True
    assert runner.voltage_limit_reached(plan.legs[1], 4.199999) is False


def test_capacity_state_delta_uses_solver_integrated_charge_not_sparse_trapezoids():
    assert capacity_state_delta_ah([0.6769, 0.50, 0.3547]) == pytest.approx(0.3222)


def test_casadi_runner_builds_author_solver_and_resumes_from_the_previous_state(monkeypatch):
    records = {}

    class Variable:
        def __init__(self, entries):
            self.entries = np.asarray(entries, dtype=float)

    step = {
        "Time [s]": Variable([0, 1800, 3600]),
        "Current [A]": Variable([-1.75, -1.75, -1.75]),
        "Terminal voltage [V]": Variable([3.8, 3.0, 2.5]),
        "Discharge capacity [A.h]": Variable([0.0, 0.875, 1.75]),
    }
    solution = SimpleNamespace(cycles=[SimpleNamespace(steps=[step])])

    def dfn(*, options):
        records["options"] = options
        return "dfn"

    class Simulation:
        def __init__(self, model, parameter_values, experiment, solver, var_pts):
            records.update(
                model=model,
                parameter_values=parameter_values,
                experiment=experiment,
                solver=solver,
                var_pts=var_pts,
            )

        def solve(self, **kwargs):
            records["solve_kwargs"] = kwargs
            return solution

    fake_pybamm = SimpleNamespace(
        lithium_ion=SimpleNamespace(DFN=dfn),
        ParameterValues=lambda values: values,
        CasadiSolver=lambda **kwargs: kwargs,
        Experiment=lambda steps: steps,
        Simulation=Simulation,
    )
    monkeypatch.setitem(__import__("sys").modules, "pybamm", fake_pybamm)

    result = CasadiSafeMj1BolRunner()({"parameter": 1.0}, build_bol_conditioning_plan(3.2).legs[0], "prior")

    assert result.delivered_ah == pytest.approx(1.75)
    assert result.voltage_limit_reached is True
    assert result.state is solution
    assert records["options"] == {"SEI": "constant", "SEI film resistance": "distributed"}
    assert records["solver"] == {
        "mode": "safe",
        "rtol": 1e-3,
        "atol": 1e-3,
        "return_solution_if_failed_early": True,
    }
    assert records["experiment"] == ["Discharge at 1.75 A until 2.5 V"]
    assert records["solve_kwargs"] == {"starting_solution": "prior", "calc_esoh": False}
