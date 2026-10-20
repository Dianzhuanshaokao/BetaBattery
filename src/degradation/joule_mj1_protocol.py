"""Published nominal cycling protocol for Joule LG INR18650-MJ1 cell 1.

The source PDF is ``data/LG_MJ1/1-s2.0-S2542435126000279-mmc3.pdf``:
Table S19 (PDF p. 57) defines M/D/H's first CC stage; Methods (p. 12)
defines the common CV1, CC2, CV2 and discharge stages; Table S1
(pp. 44-46) assigns cell 1 the DMMMM sequence. Figure S13 (p. 30)
illustrates the separate RPT diagnostic protocol. These are applied
nominal settings, not a measured current/time trace.
"""

from __future__ import annotations

from typing import Any


SOURCE_PDF_SHA256 = "920b86c8bbac7e2ec2945a2ca007f9c4836619e557877d7df687c6f562bf1bcd"
NOMINAL_CAPACITY_AH = 3.5
TEMPERATURE_K = 298.15
CELL_1_STAGE_CODES = ("D", "M", "M", "M", "M")
FIRST_CHARGE = {
    "M": (0.5, 3.8),
    "D": (2.0, 3.9),
    "H": (2.0, 4.0),
}


def _cc(phase: str, direction: str, c_rate: float, voltage_v: float) -> dict[str, Any]:
    return {
        "phase": phase,
        "control": "CC",
        "direction": direction,
        "c_rate": c_rate,
        "nominal_current_a": c_rate * NOMINAL_CAPACITY_AH,
        "until_voltage_v": voltage_v,
    }


def _cv(phase: str, direction: str, voltage_v: float, cutoff_c_rate: float) -> dict[str, Any]:
    return {
        "phase": phase,
        "control": "CV",
        "direction": direction,
        "voltage_v": voltage_v,
        "until_current_c_rate": cutoff_c_rate,
        "nominal_cutoff_current_a": cutoff_c_rate * NOMINAL_CAPACITY_AH,
    }


def cycle_step_list(protocol_code: str) -> list[dict[str, Any]]:
    """Return one published ageing cycle as an ordered, code-callable list.

    The paper specifies no rest duration between these six steps. No rest or
    exact elapsed time is added here.
    """
    if protocol_code not in FIRST_CHARGE:
        raise ValueError(f"unknown Joule MJ1 protocol {protocol_code!r}; expected M, D or H")
    first_c_rate, first_voltage_v = FIRST_CHARGE[protocol_code]
    return [
        _cc("CC1", "charge", first_c_rate, first_voltage_v),
        _cv("CV1", "charge", first_voltage_v, 0.1),
        _cc("CC2", "charge", 0.5, 4.2),
        _cv("CV2", "charge", 4.2, 0.05),
        _cc("discharge_CC", "discharge", 1.0, 2.5),
        _cv("discharge_CV", "discharge", 2.5, 0.1),
    ]


def cell_1_stage_list(start_cycle: int = 1, end_cycle: int = 500) -> list[dict[str, Any]]:
    """Return cell 1's DMMMM blocks, clipped to an inclusive cycle range.

    For a 100-cycle SBI conditional starting point, call with
    ``start_cycle=101``. The returned 101-500 blocks are all protocol M.
    """
    if (
        isinstance(start_cycle, bool)
        or isinstance(end_cycle, bool)
        or not isinstance(start_cycle, int)
        or not isinstance(end_cycle, int)
        or not 1 <= start_cycle <= end_cycle <= 500
    ):
        raise ValueError("cycle range must satisfy 1 <= start_cycle <= end_cycle <= 500")
    blocks: list[dict[str, Any]] = []
    for stage_index, code in enumerate(CELL_1_STAGE_CODES, start=1):
        published_first = 100 * (stage_index - 1) + 1
        published_last = 100 * stage_index
        first = max(start_cycle, published_first)
        last = min(end_cycle, published_last)
        if first > last:
            continue
        blocks.append(
            {
                "cell_id": 1,
                "stage_index": stage_index,
                "first_cycle": first,
                "last_cycle": last,
                "repeat_cycles": last - first + 1,
                "protocol_code": code,
                "temperature_k": TEMPERATURE_K,
                "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
                "provenance": "published_nominal_protocol_not_measured_waveform",
                "cycle_steps": cycle_step_list(code),
                "rpt_after_cycle": published_last if last == published_last else None,
            }
        )
    return blocks


def rpt_mode_list() -> list[dict[str, Any]]:
    """Return the two nominal pulse/RPT modes documented in Methods and S13.

    The SOC targets and rest/pulse durations are reported. This list is a
    protocol specification, not an executable ageing waveform: the source
    does not supply cell-specific target times or a measured full I(t).
    """
    targets = [40.0 + 2.5 * index for index in range(17)]
    modes = []
    for charge_c_rate, rest1_min, full_cv_cutoff in ((0.1, 10, 0.05), (0.5, 30, 0.2)):
        modes.append(
            {
                "charge_c_rate": charge_c_rate,
                "soc_targets_pct": list(targets),
                "rest_before_pulse_min": rest1_min,
                "pulse_direction": "discharge",
                "pulse_c_rate": 2.0,
                "pulse_duration_s": 10,
                "rest_after_pulse_min": 20,
                "full_charge_steps": [
                    _cc("RPT_charge_CC", "charge", charge_c_rate, 4.2),
                    _cv("RPT_charge_CV", "charge", 4.2, full_cv_cutoff),
                ],
                "full_discharge_steps": [
                    _cc("RPT_discharge_CC", "discharge", charge_c_rate, 2.5),
                    _cv("RPT_discharge_CV", "discharge", 2.5, full_cv_cutoff),
                ],
            }
        )
    return modes


def pybamm_rpt_pulse_steps(preparation_charge_c_rate: float) -> list[Any]:
    """Build one nominal rest–2C pulse–rest triplet from a supplied SOC state.

    The caller must provide a physically qualified state at one actual cell
    SOC target before the first rest. This only expresses the published
    protocol; it does not identify the raw CSV's first selected pulse-row
    elapsed time or reconstruct the source's preceding charge history.
    """
    import pybamm

    modes = [
        mode for mode in rpt_mode_list()
        if mode["charge_c_rate"] == preparation_charge_c_rate
    ]
    if len(modes) != 1:
        raise ValueError("RPT pulse preparation rate must be the registered 0.1C or 0.5C")
    mode = modes[0]
    return [
        pybamm.step.rest(
            duration=f"{mode['rest_before_pulse_min']} minutes",
            description="RPT_rest_before_pulse",
            tags=["RPT_rest_before_pulse"],
            skip_ok=False,
        ),
        pybamm.step.c_rate(
            mode["pulse_c_rate"],
            duration=f"{mode['pulse_duration_s']} seconds",
            description="RPT_2C_discharge_pulse",
            tags=["RPT_2C_discharge_pulse"],
            direction="discharge",
            skip_ok=False,
        ),
        pybamm.step.rest(
            duration=f"{mode['rest_after_pulse_min']} minutes",
            description="RPT_rest_after_pulse",
            tags=["RPT_rest_after_pulse"],
            skip_ok=False,
        ),
    ]


def pybamm_cycle_steps(protocol_code: str, *, max_step_duration: str = "24 hours") -> list[Any]:
    """Convert one ageing cycle to PyBaMM steps with explicit current sign.

    ``max_step_duration`` is a numerical guard, not an observed protocol time.
    A later solver must require the voltage/current event for step completion.
    """
    import pybamm

    steps = []
    for spec in cycle_step_list(protocol_code):
        if spec["control"] == "CC":
            current = -spec["c_rate"] if spec["direction"] == "charge" else spec["c_rate"]
            steps.append(
                pybamm.step.c_rate(
                    current,
                    duration=max_step_duration,
                    termination=f"{spec['until_voltage_v']:g} V",
                )
            )
        else:
            steps.append(
                pybamm.step.voltage(
                    spec["voltage_v"],
                    duration=max_step_duration,
                    termination=f"{spec['until_current_c_rate']:g}C",
                    direction=spec["direction"],
                )
            )
    return steps
