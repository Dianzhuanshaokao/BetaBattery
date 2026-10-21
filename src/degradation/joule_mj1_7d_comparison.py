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


_SHAPES = {
    "cycling_discharge_capacity_ah": (400,),
    "rpt_discharge_capacity_ah": (5,),
    "pulse_resistance_ohm": (4, 2, 17),
}
_AXES = (
    "cycling_cycles", "rpt_cycles", "pulse_rpt_cycles",
    "pulse_preparation_charge_c_rate", "pulse_nominal_soc_targets_pct",
    "pulse_actual_soc_targets_pct",
)


def _source_identity(observed):
    if (observed.get("cell_id") != 1 or observed.get("protocol_code") != "DMMMM"
            or observed.get("conditional_start_cycle") != 100):
        raise ValueError("observations must retain the cell 1 DMMMM, 100-cycle identity")
    for key, expected in (
        ("cycling_cycles", np.arange(101, 501)),
        ("rpt_cycles", [100, 200, 300, 400, 500]),
        ("pulse_rpt_cycles", [100, 200, 300, 400]),
    ):
        if not np.array_equal(np.asarray(observed[key]), expected):
            raise ValueError(f"source {key} differs from the registered observation axis")


def _pulse_point(observed, record):
    if not isinstance(record, Mapping):
        raise ValueError("each pulse diagnostic must be a mapping")
    indices = []
    for source_key, record_key in (
        ("pulse_rpt_cycles", "rpt_cycle"),
        ("pulse_preparation_charge_c_rate", "preparation_charge_c_rate"),
        ("pulse_nominal_soc_targets_pct", "nominal_soc_target_pct"),
    ):
        matches = np.flatnonzero(np.asarray(observed[source_key]) == record.get(record_key))
        if matches.size != 1:
            raise ValueError("model pulse diagnostic does not match the official cell 1 source axis")
        indices.append(int(matches[0]))
    point = tuple(indices)
    expected = {
        "cell_id": 1,
        "actual_soc_target_pct": float(np.asarray(observed["pulse_actual_soc_targets_pct"])[point]),
        "soc_definition_id": "official_v1.0.4_SOC_Data",
        "official_dcir_extractor_cycle": True,
        "full_pulse_sequence_complete": True,
        "model_soc_target_matched": True,
        "model_dcir_candidate_available": True,
        "source_sample_time_alignment_verified": False,
        "cross_source_dcir_likelihood_qualified": False,
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise ValueError("model pulse diagnostic does not match the official cell 1 source axis")
    return point, float(_finite_values(record, "resistance_ohm", ()))


def _prediction_masks(predicted):
    if "prediction_available" not in predicted:
        return {name: np.ones(shape, dtype=bool) for name, shape in _SHAPES.items()}
    masks = predicted["prediction_available"]
    if not isinstance(masks, Mapping) or set(masks) != set(_SHAPES):
        raise ValueError("prediction_available must specify exactly the three prediction channels")
    result = {}
    for name, shape in _SHAPES.items():
        mask = np.asarray(masks[name])
        if mask.shape != shape or mask.dtype != np.dtype(bool):
            raise ValueError(f"prediction_available {name} must be a boolean mask shaped {shape}")
        result[name] = mask.copy()
    return result


def _masked_prediction_values(predicted, name, mask):
    values = np.asarray(predicted[name], dtype=object)
    if values.shape != mask.shape:
        raise ValueError(f"{name} must be shaped {mask.shape}")
    if any(value is not None for value in values[~mask]):
        raise ValueError(f"unavailable {name} predictions must be None")
    available = np.asarray(values[mask], dtype=float)
    if not np.isfinite(available).all() or np.any(available <= 0):
        raise ValueError(f"available {name} predictions must be finite and positive")
    return values


def _model_pulse_resistance(observed, predicted, mask):
    diagnostics = np.asarray(predicted["pulse_diagnostics"], dtype=object)
    if diagnostics.shape != mask.shape:
        raise ValueError("pulse_diagnostics must contain RPT × preparation × SOC records")
    values = np.full(mask.shape, None, dtype=object)
    for point in np.ndindex(mask.shape):
        record = diagnostics[point]
        if not mask[point]:
            if record is not None:
                raise ValueError("unavailable pulse diagnostics must be None")
            continue
        actual_point, resistance = _pulse_point(observed, record)
        if actual_point != point:
            raise ValueError("pulse diagnostic occupies the wrong source axis position")
        values[point] = resistance
    return values


def _residual(source, model, mask):
    if mask.all():
        return np.asarray(model, dtype=float) - source
    residual = np.full(mask.shape, None, dtype=object)
    residual[mask] = np.asarray(model[mask], dtype=float) - source[mask]
    return residual


def _accepted_capacity(record, *, rpt):
    if not isinstance(record, Mapping) or record.get("accepted_for_continuation") is not True:
        raise ValueError("only an accepted coupled result can become a prediction")
    if record.get("dryout_observables", {}).get("physical_state_valid") is not True:
        raise ValueError("prediction requires an accepted local physical state")
    if record.get("boundary_update", {}).get("accepted") is not True:
        raise ValueError("prediction requires an accepted external boundary")
    forward = record["forward"]
    count = 2 if rpt else 6
    cycle = record.get("cycle_number", forward.get("cycle_number"))
    if (isinstance(cycle, (bool, np.bool_)) or not isinstance(cycle, (int, np.integer))
            or forward.get("cycle_number") != cycle
            or forward.get("cell_id") != 1 or forward.get("status") != "completed"
            or forward.get("all_named_events_completed") is not True
            or forward.get("completed_event_count") != count
            or forward.get("protocol_code") != ("DMMMM" if rpt else "M")):
        raise ValueError("prediction forward identity or named event contract differs")
    if rpt and forward.get("phase") != "rpt_discharge_conditioning":
        raise ValueError("RPT prediction requires a completed RPT discharge")
    if not rpt and not np.isfinite(float(record["whole_cell_lithium_balance_residual_mol"])):
        raise ValueError("prediction requires the recorded full-pool check")
    steps = forward["step_results"]
    if len(steps) != count or any(step.get("event_completed") is not True for step in steps):
        raise ValueError("prediction has incomplete named discharge events")
    value = sum(float(steps[index]["discharge_capacity_change_ah"]) for index in ((0, 1) if rpt else (4, 5)))
    if not np.isfinite(value) or value <= 0:
        raise ValueError("predicted discharge capacity must be finite and positive")
    return cycle, value


def build_cell_1_7d_candidate_prediction(
    observed: Mapping, *, cycling_results=(), rpt_results=(), pulse_diagnostics=(),
) -> dict:
    """Assemble accepted, serialized model records on the full source axes.

    This adapter does not load or authenticate checkpoints. The producer owns
    SHA verification and numerical gates. Absent predictions remain None with
    a false availability mask; source values never supply model predictions.
    """
    _source_identity(observed)
    result = {
        "cell_id": 1, "protocol_code": "DMMMM", "conditional_start_cycle": 100,
        **{name: np.asarray(observed[name]).copy() for name in _AXES},
        "likelihood_defined": False, "parameter_truth_available": False,
        "verdict_emitted": False,
        "unavailable_channels": tuple(observed.get("unavailable_channels", ("LLI", "LAM_NE", "LAM_PE"))),
    }
    masks = {name: np.zeros(shape, dtype=bool) for name, shape in _SHAPES.items()}
    for records, name, axis, rpt in (
        (cycling_results, "cycling_discharge_capacity_ah", "cycling_cycles", False),
        (rpt_results, "rpt_discharge_capacity_ah", "rpt_cycles", True),
    ):
        values = np.full(_SHAPES[name], None, dtype=object)
        for record in records:
            cycle, capacity = _accepted_capacity(record, rpt=rpt)
            matches = np.flatnonzero(result[axis] == cycle)
            if matches.size != 1:
                raise ValueError("prediction cycle is outside its source axis")
            index = int(matches[0])
            if masks[name][index]:
                raise ValueError("duplicate prediction cycle")
            values[index], masks[name][index] = capacity, True
        result[name] = values
    diagnostics = np.full(_SHAPES["pulse_resistance_ohm"], None, dtype=object)
    for record in pulse_diagnostics:
        point, _ = _pulse_point(observed, record)
        if masks["pulse_resistance_ohm"][point]:
            raise ValueError("duplicate pulse prediction axis")
        diagnostics[point] = dict(record)
        masks["pulse_resistance_ohm"][point] = True
    result["pulse_diagnostics"] = diagnostics
    result["prediction_available"] = masks
    return result


def compare_cell_1_7d_candidate_prediction(
    observed: Mapping,
    predicted: Mapping,
    *, require_complete: bool = True,
) -> dict:
    """Return capacity and pulse-R residual arrays on identical source axes.

    ``observed`` is the output of
    ``load_cell_1_7d_candidate_observations``. ``predicted`` must have the
    same identity/axis keys, the two capacity value keys, and a `(4,2,17)`
    array of `diagnose_model_rpt_pulse` records. The
    resistance axis is RPT 100..400 × 2 charge modes × 17 source-derived SOC
    points; RPT 500 is deliberately absent. Matching array labels here does
    not itself verify the model's pulse events or the source sample time.

    Full coverage is required by default. An explicit ``require_complete=False``
    permits descriptive residuals only at available predictions; unavailable
    entries remain None. RPT100 is reported separately as a conditioning anchor.
    """
    if not isinstance(require_complete, (bool, np.bool_)):
        raise ValueError("require_complete must be a boolean")
    _source_identity(observed)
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

    masks = _prediction_masks(predicted)
    complete = all(mask.all() for mask in masks.values())
    if require_complete and not complete:
        raise ValueError("complete predictions are required for the full comparison")
    residuals = {}
    for name in ("cycling_discharge_capacity_ah", "rpt_discharge_capacity_ah"):
        source = _finite_values(observed, name, _SHAPES[name])
        model = _masked_prediction_values(predicted, name, masks[name])
        residuals[name] = _residual(source, model, masks[name])
    name = "pulse_resistance_ohm"
    residuals[name] = _residual(
        _finite_values(observed, name, _SHAPES[name]),
        _model_pulse_resistance(observed, predicted, masks[name]), masks[name],
    )
    return {
        "cell_id": 1,
        "conditional_start_cycle": 100,
        "cycling_cycles": np.asarray(observed["cycling_cycles"]).copy(),
        "rpt_cycles": np.asarray(observed["rpt_cycles"]).copy(),
        "pulse_rpt_cycles": np.asarray(observed["pulse_rpt_cycles"]).copy(),
        "signed_residuals_model_minus_source": residuals,
        "prediction_available": masks,
        "comparison_is_partial": not complete,
        "compared_point_counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "future_compared_point_counts": {
            "cycling_discharge_capacity_ah": int(masks["cycling_discharge_capacity_ah"].sum()),
            "rpt_discharge_capacity_ah": int((masks["rpt_discharge_capacity_ah"] & (np.asarray(observed["rpt_cycles"]) > 100)).sum()),
            "pulse_resistance_ohm": int((masks["pulse_resistance_ohm"] & (np.asarray(observed["pulse_rpt_cycles"]) > 100)[:, None, None]).sum()),
        },
        "rpt100_is_conditioning_anchor": True,
        "likelihood_defined": False,
        "source_pulse_sample_elapsed_time_verified": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
    }
