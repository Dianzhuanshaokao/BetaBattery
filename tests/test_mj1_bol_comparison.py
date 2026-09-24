import numpy as np
import pytest
import pybamm

from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from degradation.initialization import (
    ConstantVoltageLeg,
    build_bol_conditioning_plan,
    cv_experiment_step,
    mj1_runtime_parameters,
    voltage_event_reached,
)
from scripts.compare_mj1_bol import comparison_metrics, final_state_vector


def test_runtime_aliases_preserve_film_resistance_and_process_real_dfn():
    original = get_base_params_mj1()
    mapped = mj1_runtime_parameters(original)
    assert 'Initial SEI thickness [m]' not in original
    assert mapped['Initial SEI thickness [m]'] == pytest.approx(5e-9)
    assert mapped['Initial SEI thickness [m]'] * mapped['SEI resistivity [Ohm.m]'] == pytest.approx(1e-3)
    model = pybamm.lithium_ion.DFN({'SEI': 'constant', 'SEI film resistance': 'distributed'})
    pybamm.ParameterValues(mapped).process_model(model)


def test_error_uses_physical_time_overlap_and_exposes_early_cutoff():
    m = comparison_metrics(np.array([0., 5., 10.]), np.array([4., 3.5, 3.]),
                           np.array([0., 5.]), np.array([4.1, 3.6]))
    assert m['rmse_mv'] == pytest.approx(100.)
    assert m['time_coverage_fraction'] == .5
    assert m['duration_error_s'] == -5.
    assert m['compared_points'] == 2


def test_casadi_voltage_event_is_valid_despite_event_root_offset():
    leg = build_bol_conditioning_plan(3.2).legs[0]
    assert voltage_event_reached(leg, 'event: Voltage < 2.5 [V] [experiment]')
    assert not voltage_event_reached(leg, 'final time')
    assert not voltage_event_reached(leg, 'event: Minimum electrolyte concentration')


def test_cv_step_stops_at_coulomb_target_or_current_cutoff():
    leg = ConstantVoltageLeg(
        name="charge_cv_to_90pct",
        direction="charge",
        voltage_v=4.2,
        current_cutoff_a=0.175,
        target_discharge_capacity_ah=0.32,
        target_soc=0.9,
    )

    step = cv_experiment_step(pybamm, leg)

    assert step.direction == "charge"
    assert step.value == pytest.approx(4.2)
    assert len(step.termination) == 2
    assert step.termination[0].value == pytest.approx(0.175)
    target = step.termination[1]
    assert target.event_function({"Discharge capacity [A.h]": 0.5}) == pytest.approx(0.18)
    assert target.event_function({"Discharge capacity [A.h]": 0.32}) == pytest.approx(0.0)


def test_final_state_serialization_uses_only_the_last_model_state():
    class CompositeSolution:
        @property
        def y(self):
            raise RuntimeError("mixed model state dimensions")

        last_state = type("LastState", (), {"y": np.array([[1.0], [2.0], [3.0]])})()

    np.testing.assert_array_equal(final_state_vector(CompositeSolution()), [1.0, 2.0, 3.0])
