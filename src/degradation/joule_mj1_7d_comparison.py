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
LEGACY_ALIGNMENT_BASIS = "legacy_actual_soc"
NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS = "nominal_reference_voltage"
_ALIGNMENT_BASES = {
    LEGACY_ALIGNMENT_BASIS,
    NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS,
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


def _reference_voltage_table(observed, payload):
    """Validate the SHA-bound fresh-reference table used by voltage alignment."""
    if not isinstance(payload, Mapping):
        raise ValueError("nominal-reference alignment requires a verified reference payload")
    source = payload.get("source")
    reference_id = payload.get("reference_id")
    if (
        payload.get("cell_id") != 1
        or payload.get("protocol_code") != "DMMMM"
        or not isinstance(reference_id, str)
        or not reference_id.strip()
        or payload.get("source_matched") is not False
        or payload.get("controller_stop_event_verified") is not False
        or not isinstance(source, Mapping)
        or not isinstance(source.get("relative_path"), str)
        or not source["relative_path"].strip()
        or not _is_sha256(source.get("sha256"))
    ):
        raise ValueError("nominal-reference alignment requires a verified reference payload")
    if (
        not np.array_equal(
            np.asarray(payload.get("nominal_soc_targets_pct")),
            np.asarray(observed["pulse_nominal_soc_targets_pct"]),
        )
        or not np.array_equal(
            np.asarray(payload.get("charge_c_rates")),
            np.asarray(observed["pulse_preparation_charge_c_rate"]),
        )
    ):
        raise ValueError("reference payload axes do not match the cell 1 source axes")
    voltages = np.asarray(payload.get("reference_voltage_v"), dtype=np.float64)
    expected_shape = (
        len(observed["pulse_preparation_charge_c_rate"]),
        len(observed["pulse_nominal_soc_targets_pct"]),
    )
    if (
        voltages.shape != expected_shape
        or not np.isfinite(voltages).all()
        or np.any(voltages <= 0)
    ):
        raise ValueError(f"reference_voltage_v must be finite and shaped {expected_shape}")
    return {
        "reference_id": reference_id,
        "reference_voltage_v": voltages.copy(),
    }


def _is_sha256(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _nominal_reference_voltage_point(observed, record, reference):
    if not isinstance(record, Mapping):
        raise ValueError("each nominal-reference pulse diagnostic must be a mapping")
    point_indices = []
    for source_key, record_key in (
        ("pulse_rpt_cycles", "rpt_cycle"),
        ("pulse_preparation_charge_c_rate", "preparation_charge_c_rate"),
        ("pulse_nominal_soc_targets_pct", "nominal_soc_target_pct"),
    ):
        matches = np.flatnonzero(np.asarray(observed[source_key]) == record.get(record_key))
        if matches.size != 1:
            raise ValueError("nominal-reference pulse does not match the source cell/RPT/mode/SOC axis")
        point_indices.append(int(matches[0]))
    point = tuple(point_indices)
    _, mode_index, soc_index = point
    actual_soc = float(np.asarray(observed["pulse_actual_soc_targets_pct"])[point])
    reference_voltage = float(reference["reference_voltage_v"][mode_index, soc_index])
    source_reference_voltage = _finite_values(record, "source_reference_voltage_v", ())
    source_actual_soc = _finite_values(record, "source_actual_soc_target_pct", ())
    model_soc = record.get("model_charge_normalized_soc_pct")
    if (
        record.get("cell_id") != 1
        or record.get("reference_id") != reference["reference_id"]
        or not np.isclose(source_reference_voltage, reference_voltage, rtol=0.0, atol=1e-12)
    ):
        raise ValueError("pulse reference_id or source reference voltage differs from the verified reference payload")
    if source_actual_soc != actual_soc:
        raise ValueError("source SOC differs from the observed cell 1 source axis")
    if (
        isinstance(model_soc, (bool, np.bool_))
        or not isinstance(model_soc, (int, float, np.integer, np.floating))
        or not np.isfinite(float(model_soc))
        or not 0.0 <= float(model_soc) <= 100.0
    ):
        raise ValueError("model charge-normalized SOC must be finite and within 0..100")
    expected_flags = {
        "full_pulse_sequence_complete": True,
        "model_dcir_candidate_available": True,
        "source_matched": False,
        "source_sample_time_alignment_verified": False,
        "cross_source_dcir_likelihood_qualified": False,
    }
    invalid_flags = [key for key, value in expected_flags.items() if record.get(key) != value]
    if invalid_flags:
        raise ValueError(f"nominal-reference pulse qualification flags differ: {invalid_flags}")
    resistance = float(_finite_values(record, "resistance_ohm", ()))
    return point, resistance, float(model_soc), source_reference_voltage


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


def _model_nominal_reference_pulse_resistance(observed, predicted, mask, reference):
    diagnostics = np.asarray(predicted["pulse_diagnostics"], dtype=object)
    if diagnostics.shape != mask.shape:
        raise ValueError("pulse_diagnostics must contain RPT × preparation × SOC records")
    values = np.full(mask.shape, None, dtype=object)
    model_soc_values = np.full(mask.shape, None, dtype=object)
    for point in np.ndindex(mask.shape):
        record = diagnostics[point]
        if not mask[point]:
            if record is not None:
                raise ValueError("unavailable pulse diagnostics must be None")
            continue
        actual_point, resistance, model_soc, _ = _nominal_reference_voltage_point(
            observed, record, reference,
        )
        if actual_point != point:
            raise ValueError("nominal-reference pulse diagnostic occupies the wrong source axis position")
        values[point] = resistance
        model_soc_values[point] = model_soc
    return values, model_soc_values


def _masked_model_soc_values(predicted, mask):
    values = np.asarray(predicted.get("model_charge_normalized_soc_pct"), dtype=object)
    if values.shape != mask.shape:
        raise ValueError("model_charge_normalized_soc_pct has the wrong source-axis shape")
    if any(value is not None for value in values[~mask]):
        raise ValueError("unavailable model charge-normalized SOC values must be None")
    available = np.asarray(values[mask], dtype=np.float64)
    if not np.isfinite(available).all() or np.any((available < 0) | (available > 100)):
        raise ValueError("available model charge-normalized SOC values must be within 0..100")
    return values


def _rpt_full_discharge_batch(record, forward, cycle):
    record_batch = record.get("batch")
    forward_batch = forward.get("batch")
    if record_batch is not None and forward_batch is not None and record_batch != forward_batch:
        raise ValueError("coupled record and forward RPT batch metadata differ")
    batch = record_batch if record_batch is not None else forward_batch
    if not isinstance(batch, Mapping):
        raise ValueError("RPT protocol-batch capacity prediction requires batch metadata")
    if (
        batch.get("kind") != "full_discharge"
        or isinstance(batch.get("mode_c_rate"), (bool, np.bool_))
        or not isinstance(batch.get("mode_c_rate"), (int, float, np.integer, np.floating))
        or float(batch["mode_c_rate"]) != 0.1
        or isinstance(batch.get("batch_index"), (bool, np.bool_))
        or not isinstance(batch.get("batch_index"), (int, np.integer))
        or batch["batch_index"] < 0
        or not isinstance(batch.get("reference_id"), str)
        or not batch["reference_id"].strip()
    ):
        raise ValueError("RPT source capacity requires the explicit 0.1C full_discharge batch")
    steps = batch.get("steps")
    step_results = forward.get("step_results")
    if (
        not isinstance(steps, list)
        or len(steps) != 2
        or any(not isinstance(step, Mapping) or not isinstance(step.get("phase"), str) for step in steps)
        or not isinstance(step_results, list)
        or len(step_results) != 2
        or [step.get("phase") for step in step_results if isinstance(step, Mapping)]
        != [step.get("phase") for step in steps]
        or any(not isinstance(step, Mapping) or step.get("event_completed") is not True for step in step_results)
    ):
        raise ValueError("RPT full-discharge batch differs from parent forward event evidence")
    if (
        forward.get("scope") not in ("single_rpt_batch", "single_mode_technical_state")
        or forward.get("full_rpt_protocol_complete") is not False
        or record.get("full_rpt_protocol_complete", False) is not False
    ):
        raise ValueError("RPT batch full_rpt_protocol_complete must remain false")
    provenance = forward.get("continuation_state_provenance")
    if (
        not isinstance(provenance, Mapping)
        or provenance.get("cell_id") != 1
        or provenance.get("completed_event") != f"rpt{cycle}_batch_complete"
        or provenance.get("rpt_cycle") != cycle
        or provenance.get("protocol_code") != "DMMMM"
        or provenance.get("state_kind") != "pybamm_solution"
        or not isinstance(provenance.get("source"), str)
        or not provenance["source"].strip()
        or provenance.get("batch_index") != batch["batch_index"]
        or provenance.get("mode_c_rate") != float(batch["mode_c_rate"])
        or provenance.get("kind") != batch["kind"]
        or provenance.get("reference_id") != batch["reference_id"]
        or provenance.get("source_matched") is not False
        or provenance.get("next_m_cycle") is not None
    ):
        raise ValueError("RPT full-discharge batch provenance differs or releases M continuation")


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
    if rpt:
        phase = forward.get("phase")
        if phase == "rpt_protocol_batch" or record.get("batch") is not None or forward.get("batch") is not None:
            _rpt_full_discharge_batch(record, forward, cycle)
        elif phase != "rpt_discharge_conditioning":
            raise ValueError("RPT prediction requires a completed single-mode discharge record")
        elif (
            forward.get("full_rpt_protocol_complete") is True
            or record.get("full_rpt_protocol_complete") is True
        ):
            raise ValueError("legacy RPT discharge cannot claim full_rpt_protocol_complete")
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
    alignment_basis: str = LEGACY_ALIGNMENT_BASIS,
    reference_voltages: Mapping | None = None,
) -> dict:
    """Assemble accepted, serialized model records on the full source axes.

    This adapter does not load or authenticate checkpoints. The producer owns
    SHA verification and numerical gates. Absent predictions remain None with
    a false availability mask; source values never supply model predictions.
    """
    _source_identity(observed)
    if not isinstance(alignment_basis, str) or alignment_basis not in _ALIGNMENT_BASES:
        raise ValueError(f"unsupported pulse alignment_basis: {alignment_basis!r}")
    reference = None
    if alignment_basis == NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS:
        reference = _reference_voltage_table(observed, reference_voltages)
    result = {
        "cell_id": 1, "protocol_code": "DMMMM", "conditional_start_cycle": 100,
        **{name: np.asarray(observed[name]).copy() for name in _AXES},
        "alignment_basis": alignment_basis,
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
    model_soc_values = np.full(_SHAPES["pulse_resistance_ohm"], None, dtype=object)
    for record in pulse_diagnostics:
        if alignment_basis == LEGACY_ALIGNMENT_BASIS:
            point, _ = _pulse_point(observed, record)
        else:
            point, _, model_soc, _ = _nominal_reference_voltage_point(
                observed, record, reference,
            )
            model_soc_values[point] = model_soc
        if masks["pulse_resistance_ohm"][point]:
            raise ValueError("duplicate pulse prediction axis")
        diagnostics[point] = dict(record)
        masks["pulse_resistance_ohm"][point] = True
    result["pulse_diagnostics"] = diagnostics
    result["prediction_available"] = masks
    if reference is not None:
        result.update({
            "reference_id": reference["reference_id"],
            "source_actual_soc_target_pct": np.asarray(
                observed["pulse_actual_soc_targets_pct"], dtype=np.float64,
            ).copy(),
            "source_reference_voltage_v": np.broadcast_to(
                reference["reference_voltage_v"],
                _SHAPES["pulse_resistance_ohm"],
            ).copy(),
            "model_charge_normalized_soc_pct": model_soc_values,
        })
    return result


def compare_cell_1_7d_candidate_prediction(
    observed: Mapping,
    predicted: Mapping,
    *, require_complete: bool = True,
    reference_voltages: Mapping | None = None,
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

    alignment_basis = predicted.get("alignment_basis", LEGACY_ALIGNMENT_BASIS)
    if not isinstance(alignment_basis, str) or alignment_basis not in _ALIGNMENT_BASES:
        raise ValueError(f"unsupported pulse alignment_basis: {alignment_basis!r}")
    reference = None
    if alignment_basis == NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS:
        reference = _reference_voltage_table(observed, reference_voltages)
        expected_reference_grid = np.broadcast_to(
            reference["reference_voltage_v"], _SHAPES["pulse_resistance_ohm"],
        )
        source_reference_grid = np.asarray(
            predicted.get("source_reference_voltage_v"), dtype=np.float64,
        )
        source_actual_soc = np.asarray(
            predicted.get("source_actual_soc_target_pct"), dtype=np.float64,
        )
        if (
            predicted.get("reference_id") != reference["reference_id"]
            or source_reference_grid.shape != _SHAPES["pulse_resistance_ohm"]
            or not np.isfinite(source_reference_grid).all()
            or not np.allclose(source_reference_grid, expected_reference_grid, rtol=0.0, atol=1e-12)
            or source_actual_soc.shape != _SHAPES["pulse_resistance_ohm"]
            or not np.array_equal(source_actual_soc, np.asarray(observed["pulse_actual_soc_targets_pct"]))
        ):
            raise ValueError("prediction source reference or actual SOC axes differ from the verified payload")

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
    if alignment_basis == LEGACY_ALIGNMENT_BASIS:
        model_pulse_values = _model_pulse_resistance(observed, predicted, masks[name])
        model_soc_values = None
    else:
        model_pulse_values, model_soc_values = _model_nominal_reference_pulse_resistance(
            observed, predicted, masks[name], reference,
        )
        supplied_model_soc = _masked_model_soc_values(predicted, masks[name])
        if any(
            float(supplied_model_soc[index]) != float(model_soc_values[index])
            for index in zip(*np.where(masks[name]))
        ):
            raise ValueError("model charge-normalized SOC differs from pulse diagnostics")
    residuals[name] = _residual(
        _finite_values(observed, name, _SHAPES[name]),
        model_pulse_values, masks[name],
    )
    result = {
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
    result["alignment_basis"] = alignment_basis
    if reference is not None:
        result.update({
            "reference_id": reference["reference_id"],
            "source_actual_soc_target_pct": source_actual_soc.copy(),
            "source_reference_voltage_v": source_reference_grid.copy(),
            "model_charge_normalized_soc_pct": model_soc_values,
        })
    return result
