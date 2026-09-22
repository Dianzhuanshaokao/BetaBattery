import numpy as np
import pytest
import pybamm

from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
from degradation.initialization import mj1_runtime_parameters, voltage_event_reached, build_bol_conditioning_plan
from scripts.compare_mj1_bol import comparison_metrics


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
