import json
from pathlib import Path

import numpy as np
import pytest

from degradation.eol_backend import (
    SolverProfile,
    extract_physical_cycle_result,
    solver_profile_kwargs,
)
from lifecycle.contracts import LifecycleState


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


class _Signal:
    def __init__(self, entries):
        self.entries = np.asarray(entries, dtype=float)


class _Solution:
    def __init__(self, variables, steps):
        self.variables = {key: _Signal(value) for key, value in variables.items()}
        self.cycles = [type("Cycle", (), {"steps": steps})()]
        self.last_state = "last-state-sentinel"

    def __getitem__(self, key):
        return self.variables[key]


def _step(**variables):
    return _Solution(variables, [])


def _valid_solution():
    charge_1 = _step(
        **{
            "Time [s]": [0.0, 1800.0],
            "Current [A]": [-0.74, -0.74],
            "Negative electrode lithium plating reaction overpotential [V]": [0.02, -0.01],
        }
    )
    charge_2 = _step(
        **{
            "Time [s]": [1800.0, 2400.0],
            "Current [A]": [-0.50, -0.15],
            "Negative electrode lithium plating reaction overpotential [V]": [-0.02, 0.01],
        }
    )
    rest_1 = _step(**{"Time [s]": [2400.0, 4200.0], "Current [A]": [0.0, 0.0]})
    discharge = _step(
        **{
            "Time [s]": [4200.0, 7000.0],
            "Current [A]": [0.74, 0.74],
            "Discharge capacity [A.h]": [0.0, 0.70],
        }
    )
    rest_2 = _step(**{"Time [s]": [7000.0, 8800.0], "Current [A]": [0.0, 0.0]})
    variables = {
        "Resistance [Ohm]": [0.030, 0.031],
        "Loss of lithium inventory [%]": [0.0, 1.0],
        "Loss of active material in negative electrode [%]": [0.0, 2.0],
        "Loss of active material in positive electrode [%]": [0.0, 3.0],
        "Volume-averaged cell temperature [K]": [283.15, 290.0, 288.0],
        "Volume-averaged surface temperature [K]": [283.15, 288.0, 287.0],
        "Terminal voltage [V]": [2.7, 4.2, 3.0],
        "Throughput capacity [A.h]": [0.0, 1.48],
        "Negative SEI thickness [m]": [[5.0e-9, 6.0e-9], [5.0e-9, 7.0e-9]],
        "Negative particle surface concentration [mol.m-3]": [[100.0, 90.0], [110.0, 100.0]],
        "Positive particle surface concentration [mol.m-3]": [[200.0, 190.0], [210.0, 220.0]],
        "Electrolyte potential [V]": [[0.0, -0.01], [0.02, 0.03]],
    }
    return _Solution(variables, [charge_1, charge_2, rest_1, discharge, rest_2])


def test_extract_physical_cycle_result_uses_required_solution_signals():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    state = LifecycleState(100.0, 0.030, 283.15, 0.0)

    result = extract_physical_cycle_result(_valid_solution(), state, config, charge_step_count=2)

    assert result.discharge_capacity_ah == pytest.approx(0.70)
    assert result.next_state.soh == pytest.approx(100.0 * 0.70 / 0.74)
    assert result.next_state.resistance_ohm == pytest.approx(0.031)
    assert result.next_state.temperature_k == pytest.approx(288.0)
    assert result.next_state.throughput_ah == pytest.approx(1.48)
    assert result.next_state.lli_pct == pytest.approx(1.0)
    assert result.next_state.lam_ne_pct == pytest.approx(2.0)
    assert result.next_state.lam_pe_pct == pytest.approx(3.0)
    assert result.next_state.soh_trend == pytest.approx(result.next_state.soh - 100.0)
    assert result.next_state.resistance_trend == pytest.approx(0.001)
    assert result.next_state.uncertainty_score == 0.0
    assert result.diagnostics == pytest.approx(
        {"charging_time_hours": 2.0 / 3.0, "t_max_k": 290.0, "v_max_v": 4.2}
    )
    assert result.risks.plating_risk == pytest.approx(0.4)
    assert result.privileged_obs.eta_plating == pytest.approx(-0.02)
    assert result.privileged_obs.delta_l_sei == pytest.approx(1.5e-9)
    assert result.privileged_obs.cs_surf_ne == pytest.approx(95.0)
    assert result.privileged_obs.cs_surf_pe == pytest.approx(205.0)
    assert result.privileged_obs.delta_phi_e == pytest.approx(0.04)
    assert result.privileged_obs.delta_temp_core_surf == pytest.approx(2.0)
    assert result.last_solution == "last-state-sentinel"


@pytest.mark.parametrize(
    "missing_key",
    [
        "Resistance [Ohm]",
        "Loss of lithium inventory [%]",
        "Loss of active material in negative electrode [%]",
        "Loss of active material in positive electrode [%]",
        "Volume-averaged cell temperature [K]",
        "Volume-averaged surface temperature [K]",
        "Terminal voltage [V]",
        "Throughput capacity [A.h]",
        "Negative SEI thickness [m]",
        "Negative particle surface concentration [mol.m-3]",
        "Positive particle surface concentration [mol.m-3]",
        "Electrolyte potential [V]",
    ],
)
def test_extract_physical_cycle_result_fails_when_required_signal_is_missing(missing_key):
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    solution = _valid_solution()
    del solution.variables[missing_key]

    with pytest.raises(RuntimeError, match="missing or invalid"):
        extract_physical_cycle_result(
            solution,
            LifecycleState(100.0, 0.030, 283.15, 0.0),
            config,
            charge_step_count=2,
        )


def test_extract_physical_cycle_result_rejects_nonfinite_discharge_capacity():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    solution = _valid_solution()
    solution.cycles[0].steps[3].variables["Discharge capacity [A.h]"] = _Signal([0.0, np.nan])

    with pytest.raises(RuntimeError, match="discharge capacity"):
        extract_physical_cycle_result(
            solution,
            LifecycleState(100.0, 0.030, 283.15, 0.0),
            config,
            charge_step_count=2,
        )


def test_extract_skips_empty_charge_steps_and_locates_discharge_by_current_sign():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    solution = _valid_solution()
    solution.cycles[0].steps.insert(1, _step())

    result = extract_physical_cycle_result(
        solution,
        LifecycleState(100.0, 0.030, 283.15, 0.0),
        config,
        charge_step_count=3,
    )

    assert result.discharge_capacity_ah == pytest.approx(0.70)
    assert result.diagnostics["charging_time_hours"] == pytest.approx(2.0 / 3.0)
    assert result.privileged_obs.eta_plating == pytest.approx(-0.02)


def test_extract_rejects_nonempty_step_without_current_signal():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    solution = _valid_solution()
    del solution.cycles[0].steps[0].variables["Current [A]"]

    with pytest.raises(RuntimeError, match="step current"):
        extract_physical_cycle_result(
            solution,
            LifecycleState(100.0, 0.030, 283.15, 0.0),
            config,
            charge_step_count=2,
        )


def test_extract_physical_cycle_result_requires_plating_overpotential_in_every_charge_step():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    solution = _valid_solution()
    del solution.cycles[0].steps[1].variables[
        "Negative electrode lithium plating reaction overpotential [V]"
    ]

    with pytest.raises(RuntimeError, match="plating overpotential"):
        extract_physical_cycle_result(
            solution,
            LifecycleState(100.0, 0.030, 283.15, 0.0),
            config,
            charge_step_count=2,
        )


def test_solver_profiles_have_the_approved_tolerances():
    assert solver_profile_kwargs(SolverProfile.IDAKLU_DEFAULT) == {
        "rtol": 1.0e-4,
        "atol": 1.0e-4,
    }
    assert solver_profile_kwargs(SolverProfile.CASADI_CONSERVATIVE) == {
        "mode": "safe",
        "rtol": 1.0e-5,
        "atol": 1.0e-6,
        "dt_max": 60.0,
        "max_step_decrease_count": 20,
        "return_solution_if_failed_early": False,
        "extra_options_setup": {"max_num_steps": 100000},
    }
