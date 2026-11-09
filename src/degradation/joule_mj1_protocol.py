"""Published nominal cycling protocol for Joule LG INR18650-MJ1 cell 1.

The source PDF is ``data/LG_MJ1/1-s2.0-S2542435126000279-mmc3.pdf``:
Table S19 (PDF p. 57) defines M/D/H's first CC stage; Methods (p. 12)
defines the common CV1, CC2, CV2 and discharge stages; Table S1
(pp. 44-46) assigns cell 1 the DMMMM sequence. Figure S13 (p. 30)
illustrates the separate RPT diagnostic protocol. These are applied
nominal settings, not a measured current/time trace.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


SOURCE_PDF_SHA256 = "920b86c8bbac7e2ec2945a2ca007f9c4836619e557877d7df687c6f562bf1bcd"
NOMINAL_CAPACITY_AH = 3.5
TEMPERATURE_K = 298.15
CELL_1_STAGE_CODES = ("D", "M", "M", "M", "M")
FRESH_RPT_REFERENCE_ID = "cell_1_fresh_first_logged_voltage"
FRESH_RPT_REFERENCE_RELATIVE_PATH = "raw/relaxation data/F/RAW CSV/F_1.csv"
FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED = {
    "0.1C": list(range(1, 18)),
    "0.5C": list(range(18, 35)),
}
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


def cell_stage_list(
    protocol_code_history: str,
    cell_id: int,
    start_cycle: int = 1,
    end_cycle: int = 500,
) -> list[dict[str, Any]]:
    """Return generic cell stage blocks for a five-letter M/D/H history."""
    if (
        not isinstance(protocol_code_history, str)
        or len(protocol_code_history) != 5
        or any(code not in FIRST_CHARGE for code in protocol_code_history)
    ):
        raise ValueError("protocol_code_history must be five M/D/H codes")
    if isinstance(cell_id, bool) or not isinstance(cell_id, int) or cell_id <= 0:
        raise ValueError("cell_id must be a positive integer")
    if (
        isinstance(start_cycle, bool)
        or isinstance(end_cycle, bool)
        or not isinstance(start_cycle, int)
        or not isinstance(end_cycle, int)
        or not 1 <= start_cycle <= end_cycle <= 500
    ):
        raise ValueError("cycle range must satisfy 1 <= start_cycle <= end_cycle <= 500")
    blocks: list[dict[str, Any]] = []
    for stage_index, code in enumerate(protocol_code_history, start=1):
        published_first = 100 * (stage_index - 1) + 1
        published_last = 100 * stage_index
        first = max(start_cycle, published_first)
        last = min(end_cycle, published_last)
        if first > last:
            continue
        blocks.append(
            {
                "cell_id": cell_id,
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


def cell_1_stage_list(start_cycle: int = 1, end_cycle: int = 500) -> list[dict[str, Any]]:
    """Legacy wrapper for the registered cell-1 DMMMM history."""
    return cell_stage_list("DMMMM", 1, start_cycle=start_cycle, end_cycle=end_cycle)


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


def _validated_rpt_reference(
    reference: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(reference, Mapping):
        raise ValueError("RPT voltage reference must be a mapping")
    cell_id = reference.get("cell_id")
    if (
        isinstance(cell_id, bool)
        or not isinstance(cell_id, int) or cell_id <= 0
        or reference.get("reference_id") != f"cell_{cell_id}_fresh_first_logged_voltage"
    ):
        raise ValueError("RPT voltage reference identity is not the requested cell Fresh proxy")
    cell_stage_list(reference.get("protocol_code"), cell_id)
    if reference.get("source_matched") is not False:
        raise ValueError("unverified Fresh reference must keep source_matched=false")
    if reference.get("controller_stop_event_verified") is not False:
        raise ValueError(
            "unverified Fresh reference must keep controller_stop_event_verified=false"
        )

    source = reference.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("RPT voltage reference provenance is required")
    if (
        source.get("relative_path") != f"raw/relaxation data/F/RAW CSV/F_{cell_id}.csv"
        or isinstance(source.get("row_zero_based"), bool)
        or source.get("row_zero_based") != 0
        or source.get("columns_zero_based_by_mode") != FRESH_RPT_REFERENCE_COLUMNS_ZERO_BASED
    ):
        raise ValueError("RPT voltage reference source row or columns are not registered")
    modes = rpt_mode_list()
    expected_targets = np.asarray(modes[0]["soc_targets_pct"], dtype=np.float64)
    expected_rates = np.asarray([mode["charge_c_rate"] for mode in modes], dtype=np.float64)
    try:
        targets = np.asarray(reference["nominal_soc_targets_pct"], dtype=np.float64)
        rates = np.asarray(reference["charge_c_rates"], dtype=np.float64)
        voltages = np.asarray(reference["reference_voltage_v"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("RPT voltage reference axes or values are invalid") from exc
    if (
        targets.shape != (17,)
        or not np.array_equal(targets, expected_targets)
        or rates.shape != (2,)
        or not np.array_equal(rates, expected_rates)
    ):
        raise ValueError("RPT voltage reference axes do not match the registered modes")
    if (
        voltages.shape != (2, 17)
        or not np.isfinite(voltages).all()
        or np.any(np.diff(voltages, axis=1) <= 0)
        or np.any(voltages < 2.5)
        or np.any(voltages > 4.2)
    ):
        raise ValueError("RPT reference voltages must be finite, increasing, and within 2.5–4.2 V")
    return targets, rates, voltages


def nominal_rpt_batch_plan(
    rpt_cycle: int,
    reference: Mapping[str, Any],
    *,
    anchor_at_0p1c_discharge: bool = False,
) -> dict[str, Any]:
    """Build ordered nominal RPT batches against an unverified voltage proxy.

    This is a pure protocol plan. It does not solve a model or promote the
    Fresh first-row voltage proxy to a verified controller stop event.
    """
    if (
        isinstance(rpt_cycle, bool)
        or not isinstance(rpt_cycle, int)
        or rpt_cycle not in (100, 200, 300, 400, 500)
    ):
        raise ValueError("rpt_cycle must be one of 100, 200, 300, 400, or 500")
    if not isinstance(anchor_at_0p1c_discharge, bool):
        raise ValueError("anchor_at_0p1c_discharge must be boolean")
    targets, charge_c_rates, reference_voltages = _validated_rpt_reference(reference)
    modes = rpt_mode_list()
    batches: list[dict[str, Any]] = []

    def add_batch(
        mode_index: int,
        kind: str,
        soc_index: int | None,
        steps: list[dict[str, Any]],
    ) -> None:
        batches.append(
            {
                "rpt_cycle": rpt_cycle,
                "cell_id": reference["cell_id"],
                "history_code": reference["protocol_code"],
                "batch_index": len(batches),
                "mode_c_rate": float(charge_c_rates[mode_index]),
                "kind": kind,
                "soc_index": soc_index,
                "nominal_soc_target_pct": (
                    None if soc_index is None else float(targets[soc_index])
                ),
                "reference_id": reference["reference_id"],
                "steps": steps,
            }
        )

    def full_steps(mode_index: int, kind: str) -> list[dict[str, Any]]:
        rate_tag = f"{charge_c_rates[mode_index]:g}".replace(".", "p") + "c"
        source_steps = modes[mode_index][f"{kind}_steps"]
        steps = []
        for step_index, source_step in enumerate(source_steps):
            step = dict(source_step)
            control_tag = step["control"].lower()
            step["phase"] = f"rpt{rpt_cycle}_{rate_tag}_{kind}_{control_tag}_{step_index:02d}"
            step["termination_kind"] = "event"
            steps.append(step)
        return steps

    for mode_index, mode in enumerate(modes):
        if anchor_at_0p1c_discharge and mode_index == 0:
            add_batch(
                mode_index,
                "full_discharge",
                None,
                full_steps(mode_index, "full_discharge"),
            )
            continue

        rate_tag = f"{charge_c_rates[mode_index]:g}".replace(".", "p") + "c"
        for soc_index, target in enumerate(targets):
            prefix = f"rpt{rpt_cycle}_{rate_tag}_soc_{soc_index:02d}"
            charge_step = _cc(
                f"{prefix}_charge_to_reference_voltage",
                "charge",
                float(charge_c_rates[mode_index]),
                float(reference_voltages[mode_index, soc_index]),
            )
            charge_step["termination_kind"] = "event"
            pulse_step = {
                "phase": f"{prefix}_pulse_2c_discharge",
                "control": "CC",
                "direction": "discharge",
                "c_rate": mode["pulse_c_rate"],
                "nominal_current_a": mode["pulse_c_rate"] * NOMINAL_CAPACITY_AH,
                "termination_kind": "duration",
                "duration_s": mode["pulse_duration_s"],
            }
            steps = [
                charge_step,
                {
                    "phase": f"{prefix}_rest1",
                    "control": "REST",
                    "direction": "rest",
                    "termination_kind": "duration",
                    "duration_s": mode["rest_before_pulse_min"] * 60,
                },
                pulse_step,
                {
                    "phase": f"{prefix}_rest2",
                    "control": "REST",
                    "direction": "rest",
                    "termination_kind": "duration",
                    "duration_s": mode["rest_after_pulse_min"] * 60,
                },
            ]
            add_batch(mode_index, "pulse_point", soc_index, steps)

        add_batch(mode_index, "full_charge", None, full_steps(mode_index, "full_charge"))
        add_batch(mode_index, "full_discharge", None, full_steps(mode_index, "full_discharge"))

    return {
        "rpt_cycle": rpt_cycle,
        "reference_id": reference["reference_id"],
        "reference_source": dict(reference["source"]),
        "anchor_at_0p1c_discharge": anchor_at_0p1c_discharge,
        "source_matched": False,
        "controller_stop_event_verified": False,
        "batch_count": len(batches),
        "step_count": sum(len(batch["steps"]) for batch in batches),
        "batches": batches,
    }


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
                    termination=f"{float(spec['until_voltage_v'])!r} V",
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
