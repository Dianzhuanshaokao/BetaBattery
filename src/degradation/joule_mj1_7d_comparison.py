"""Strictly align cell 1 ageing predictions with qualified source channels.

This module computes signed numerical residuals only. It does not choose a
likelihood, declare a parameter truth, or resolve the source pulse sample time.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def _same_axis(observed: Mapping, predicted: Mapping, name: str) -> None:
    if name not in predicted or not np.array_equal(
        np.asarray(observed[name]), np.asarray(predicted[name])
    ):
        raise ValueError(f"prediction {name} does not match the cell 1 source axis")


def _finite_values(payload: Mapping, name: str, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(payload[name], dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{name} must be finite, positive, and shaped {shape}")
    return values


def _model_pulse_resistance(observed: Mapping, predicted: Mapping) -> np.ndarray:
    """Require one completed, source-labelled model diagnostic per R point."""
    diagnostics = np.asarray(predicted["pulse_diagnostics"], dtype=object)
    if diagnostics.shape != (4, 2, 17):
        raise ValueError("pulse_diagnostics must contain RPT × preparation × SOC records")
    values = np.empty((4, 2, 17), dtype=np.float64)
    for checkpoint in range(4):
        for mode in range(2):
            for soc_index in range(17):
                record = diagnostics[checkpoint, mode, soc_index]
                if not isinstance(record, Mapping):
                    raise ValueError("each pulse diagnostic must be a mapping")
                expected = {
                    "cell_id": 1,
                    "rpt_cycle": int(observed["pulse_rpt_cycles"][checkpoint]),
                    "preparation_charge_c_rate": float(
                        observed["pulse_preparation_charge_c_rate"][mode]
                    ),
                    "nominal_soc_target_pct": float(
                        observed["pulse_nominal_soc_targets_pct"][soc_index]
                    ),
                    "actual_soc_target_pct": float(
                        observed["pulse_actual_soc_targets_pct"][checkpoint, mode, soc_index]
                    ),
                    "soc_definition_id": "official_v1.0.4_SOC_Data",
                    "official_dcir_extractor_cycle": True,
                    "full_pulse_sequence_complete": True,
                    "model_soc_target_matched": True,
                    "model_dcir_candidate_available": True,
                    "source_sample_time_alignment_verified": False,
                    "cross_source_dcir_likelihood_qualified": False,
                }
                if any(record.get(key) != value for key, value in expected.items()):
                    raise ValueError(
                        "model pulse diagnostic does not match the official cell 1 source axis"
                    )
                resistance = _finite_values(record, "resistance_ohm", ())
                values[checkpoint, mode, soc_index] = resistance
    return values


def compare_cell_1_7d_candidate_prediction(
    observed: Mapping,
    predicted: Mapping,
) -> dict:
    """Return capacity and pulse-R residual arrays on identical source axes.

    ``observed`` is the output of
    ``load_cell_1_7d_candidate_observations``. ``predicted`` must have the
    same identity/axis keys, the two capacity value keys, and a `(4,2,17)`
    array of `diagnose_model_rpt_pulse` records. The
    resistance axis is RPT 100..400 × 2 charge modes × 17 source-derived SOC
    points; RPT 500 is deliberately absent. Matching array labels here does
    not itself verify the model's pulse events or the source sample time.
    """
    if (
        observed.get("cell_id") != 1
        or predicted.get("cell_id") != 1
        or observed.get("protocol_code") != "DMMMM"
        or predicted.get("protocol_code") != "DMMMM"
        or observed.get("conditional_start_cycle") != 100
        or predicted.get("conditional_start_cycle") != 100
    ):
        raise ValueError("prediction must retain the cell 1 DMMMM, 100-cycle identity")
    for name in (
        "cycling_cycles",
        "rpt_cycles",
        "pulse_rpt_cycles",
        "pulse_preparation_charge_c_rate",
        "pulse_nominal_soc_targets_pct",
        "pulse_actual_soc_targets_pct",
    ):
        _same_axis(observed, predicted, name)
    if not np.array_equal(np.asarray(observed["pulse_rpt_cycles"]), [100, 200, 300, 400]):
        raise ValueError("only official-source RPT 100..400 DCIR may enter this comparison")

    shapes = {
        "cycling_discharge_capacity_ah": (400,),
        "rpt_discharge_capacity_ah": (5,),
    }
    residuals = {}
    for name, shape in shapes.items():
        source = _finite_values(observed, name, shape)
        model = _finite_values(predicted, name, shape)
        residuals[name] = model - source
    residuals["pulse_resistance_ohm"] = _model_pulse_resistance(
        observed, predicted
    ) - _finite_values(observed, "pulse_resistance_ohm", (4, 2, 17))
    return {
        "cell_id": 1,
        "conditional_start_cycle": 100,
        "cycling_cycles": np.asarray(observed["cycling_cycles"]).copy(),
        "rpt_cycles": np.asarray(observed["rpt_cycles"]).copy(),
        "pulse_rpt_cycles": np.asarray(observed["pulse_rpt_cycles"]).copy(),
        "signed_residuals_model_minus_source": residuals,
        "likelihood_defined": False,
        "source_pulse_sample_elapsed_time_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
