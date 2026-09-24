"""Match VITO's selected 30 s discharge pulse to the simulated R definition."""

from __future__ import annotations

import numpy as np
import pandas as pd


def endpoint_resistance_ohm(rest_voltage_v, rest_current_a, pulse_voltage_v, pulse_current_a):
    """Use pulse-end minus adjacent-rest-end voltage and project-sign current."""
    delta_v = float(pulse_voltage_v) - float(rest_voltage_v)
    delta_i = float(pulse_current_a) - float(rest_current_a)
    if not np.isfinite([delta_v, delta_i]).all() or delta_i >= -0.01:
        raise ValueError("resistance requires a finite discharge current step")
    resistance = delta_v / delta_i
    if not np.isfinite(resistance) or resistance <= 0:
        raise ValueError("selected discharge pulse has invalid resistance")
    return resistance


def selected_endpoint_rows(summary: pd.DataFrame, dcir: pd.DataFrame):
    """Source rows needed to audit each RPT's first valid discharge pulse."""
    chosen = summary.loc[summary.resistance_ohm.notna(), "resistance_measurement_id"]
    selected = dcir[dcir.measurement_id.isin(chosen.astype(int))]
    if len(selected) != len(chosen):
        raise ValueError("selected resistance pulse ID is missing or duplicated")
    rows = set(selected.baseline_source_row.astype(int))
    rows.update(selected.source_row_start.astype(int))
    rows.update(selected.source_row_end.astype(int))
    return tuple(sorted(rows))


def build_pulse_contracts(
    summary: pd.DataFrame,
    dcir: pd.DataFrame,
    measurements: pd.DataFrame,
    endpoints: dict[int, tuple[float, float, float, int]],
):
    """Bind the selected measured pulse to exact source rows and replay inputs."""
    selected = summary[summary.resistance_ohm.notna()]
    inventory = measurements.set_index("measurement_id")
    rest_by_end = measurements.set_index("source_row_end")
    if not inventory.index.is_unique or not rest_by_end.index.is_unique:
        raise ValueError("measurement IDs and source endpoints must be unique")
    records = []
    for observation in selected.itertuples(index=False):
        pulse_id = int(observation.resistance_measurement_id)
        matches = dcir[dcir.measurement_id.eq(pulse_id)]
        if len(matches) != 1:
            raise ValueError(f"selected DCIR pulse {pulse_id} is missing or duplicated")
        pulse = matches.iloc[0]
        baseline_row = int(pulse.baseline_source_row)
        pulse_start = int(pulse.source_row_start)
        pulse_end = int(pulse.source_row_end)
        rest = rest_by_end.loc[baseline_row]
        if (
            pulse.direction != "discharge"
            or rest.measurement_role != "rest"
            or baseline_row + 1 != pulse_start
            or int(pulse.rpt_id) != int(observation.rpt_id)
            or not 29 <= float(pulse.pulse_duration_s) <= 31
        ):
            raise ValueError(f"pulse {pulse_id} does not match the RPT rest→discharge protocol")
        rest_t, rest_v, rest_i, rest_id = endpoints[baseline_row]
        start_t, _, _, start_id = endpoints[pulse_start]
        end_t, end_v, end_i, end_id = endpoints[pulse_end]
        if rest_id != int(rest.measurement_id) or start_id != pulse_id or end_id != pulse_id:
            raise ValueError(f"pulse {pulse_id} trace endpoint has the wrong measurement ID")
        if abs((end_t - start_t) - float(pulse.pulse_duration_s)) > 1e-3:
            raise ValueError(f"pulse {pulse_id} trace duration does not match DCIR inventory")
        calculated = endpoint_resistance_ohm(rest_v, rest_i, end_v, end_i)
        if (
            not np.isclose(calculated, float(pulse.resistance_ohm), atol=1e-7, rtol=0)
            or not np.isclose(calculated, float(observation.resistance_ohm), atol=1e-7, rtol=0)
            or not np.isclose(end_v-rest_v, float(pulse.delta_voltage_v), atol=1e-7, rtol=0)
            or not np.isclose(end_i-rest_i, float(pulse.delta_current_a), atol=1e-7, rtol=0)
        ):
            raise ValueError(f"pulse {pulse_id} source endpoints disagree with published R")
        run = inventory.loc[pulse_id]
        records.append({
            "rpt_id": int(observation.rpt_id),
            "rest_measurement_id": rest_id,
            "pulse_measurement_id": pulse_id,
            "rest_end_source_row": baseline_row,
            "pulse_start_source_row": pulse_start,
            "pulse_end_source_row": pulse_end,
            "rest_duration_s": float(rest.duration_s),
            "pulse_duration_s": float(pulse.pulse_duration_s),
            "rest_end_voltage_v": rest_v,
            "rest_end_current_a": rest_i,
            "pulse_end_voltage_v": end_v,
            "pulse_end_current_a": end_i,
            "pulse_current_median_a": float(run.current_median_a),
            "measured_resistance_ohm": calculated,
            "soc_pct": np.nan,
            "soc_status": "not_established_by_source",
            "definition": "(pulse_end_voltage-rest_end_voltage)/(pulse_end_current-rest_end_current)",
        })
    return pd.DataFrame.from_records(records)


def simulated_pulse_resistance_ohm(rest_step, pulse_step):
    """Apply the measured endpoint definition to two consecutive PyBaMM steps."""
    time = np.asarray(pulse_step["Time [s]"].entries, dtype=float).ravel()
    if len(time) < 2 or not 29 <= time[-1] - time[0] <= 31:
        raise ValueError("simulated pulse must span 29–31 seconds")
    rest_v = float(np.asarray(rest_step["Terminal voltage [V]"].entries).ravel()[-1])
    pulse_v = float(np.asarray(pulse_step["Terminal voltage [V]"].entries).ravel()[-1])
    # PyBaMM takes discharge as positive; canonical VITO uses discharge as negative.
    rest_i = -float(np.asarray(rest_step["Current [A]"].entries).ravel()[-1])
    pulse_i = -float(np.asarray(pulse_step["Current [A]"].entries).ravel()[-1])
    return endpoint_resistance_ohm(rest_v, rest_i, pulse_v, pulse_i)


def matched_pulse_steps(pybamm, pulse_contract):
    """Use the measured adjacent rest and 30 s discharge as PyBaMM steps."""
    rest_seconds = float(pulse_contract["rest_duration_s"])
    pulse_seconds = float(pulse_contract["pulse_duration_s"])
    current_project = float(pulse_contract["pulse_current_median_a"])
    if rest_seconds <= 0 or not 29 <= pulse_seconds <= 31 or current_project >= 0:
        raise ValueError("selected RPT pulse protocol is not a valid discharge pulse")
    return (
        pybamm.step.rest(duration=rest_seconds),
        pybamm.step.current(-current_project, duration=pulse_seconds),
    )
