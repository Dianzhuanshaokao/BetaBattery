"""Deterministic raw and difference views for the fixed cell-1 7D target."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from degradation.joule_mj1_7d_comparison import (
    NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS,
    compare_cell_1_7d_candidate_prediction,
)


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/internal/joule_mj1_7d_observation.json"
_BLOCKS = (
    {"name": "m_capacity", "target_cycle_range_inclusive": [102, 500], "reference_cycle": 101, "count": 399, "unit": "Ah"},
    {"name": "rpt_capacity", "target_cycles": [200, 300, 400, 500], "reference_cycle": 100, "count": 4, "unit": "Ah"},
    {"name": "pulse_r_0p5c", "target_cycles": [200, 300, 400], "reference_cycle": 100, "preparation_charge_c_rate": 0.5, "soc_point_count": 17, "count": 51, "unit": "ohm"},
    {"name": "pulse_r_0p1c", "target_cycles": [300, 400], "reference_cycle": 200, "preparation_charge_c_rate": 0.1, "soc_point_count": 17, "count": 34, "unit": "ohm"},
)
_RAW_ORDER = [
    "m_capacity_cycles101_500",
    "rpt_capacity_cycles200_500",
    "pulse_r_cycles200_400_mode0p1_then0p5_soc_source_order",
]


def _load_config(config: Mapping | None) -> Mapping:
    if config is None:
        payload = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = config
    else:
        raise ValueError("config must be a mapping")
    if not isinstance(payload, Mapping):
        raise ValueError("observation config must be a mapping")
    required = dict(
        purpose="joule_mj1_7d_difference_observation", method_approved=True,
        new_numerical_execution_authorized=False, training_authorized=False,
        noise_model_defined=False, covariance_defined=False, likelihood_defined=False,
        dataset_ready_for_training=False, source_matched=False,
        default_representation="difference", mutually_exclusive_representations=True,
        raw_dimension=506, difference_dimension=488,
        rpt100_capacity_is_independent_target=False, rpt500_pulse_in_target=False,
    )
    for key, expected in required.items():
        if payload.get(key) != expected:
            raise ValueError(f"observation config {key} must be {expected!r}")
    if payload.get("raw_order") != _RAW_ORDER:
        raise ValueError("observation config raw_order differs from the registered order")
    blocks = payload.get("difference_blocks")
    if not isinstance(blocks, list) or len(blocks) != len(_BLOCKS):
        raise ValueError("observation config must define four registered difference blocks")
    for actual, expected in zip(blocks, _BLOCKS, strict=True):
        if not isinstance(actual, Mapping) or any(actual.get(key) != value for key, value in expected.items()):
            raise ValueError(f"observation config difference block {expected['name']} differs")
    return payload


def _float_values(values, mask: np.ndarray, name: str, *, allow_zero: bool = False) -> np.ndarray:
    values = np.asarray(values, dtype=object)
    if values.shape != mask.shape:
        raise ValueError(f"{name} values do not match their availability mask")
    result = np.full(mask.shape, np.nan, dtype=np.float64)
    for index in zip(*np.where(mask)):
        value = values[index]
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"available {name} value must be numeric")
        value = float(value)
        if not np.isfinite(value) or (value < 0 if allow_zero else value <= 0):
            raise ValueError(f"available {name} value is outside its finite range")
        result[index] = value
    return result


def _pulse_values(predicted: Mapping, mask: np.ndarray) -> np.ndarray:
    records = np.asarray(predicted["pulse_diagnostics"], dtype=object)
    if records.shape != mask.shape:
        raise ValueError("pulse diagnostics do not match their availability mask")
    result = np.full(mask.shape, np.nan, dtype=np.float64)
    for index in zip(*np.where(mask)):
        record = records[index]
        if not isinstance(record, Mapping):
            raise ValueError("available pulse prediction must have a diagnostic record")
        value = record.get("resistance_ohm")
        if isinstance(value, (bool, np.bool_)) or not np.isfinite(float(value)) or float(value) <= 0:
            raise ValueError("available pulse resistance must be finite and positive")
        result[index] = float(value)
    return result


def _pack(values, predictions, source_masks, prediction_masks, coordinates, references, dimension):
    paired = {
        name: np.asarray(source_masks[name], dtype=bool) & np.asarray(prediction_masks[name], dtype=bool)
        for name in values
    }
    actual = sum(np.asarray(array).size for array in values.values())
    if actual != dimension:
        raise ValueError(f"representation has dimension {actual}, expected {dimension}")
    return {
        "dimension": dimension,
        "channel_order": tuple(values),
        "observed_values": values,
        "predicted_values": predictions,
        "source_available": source_masks,
        "prediction_available": prediction_masks,
        "paired_available": paired,
        "coordinates": coordinates,
        "units": {"cycling_discharge_capacity_ah": "Ah", "rpt_discharge_capacity_ah": "Ah", "pulse_resistance_ohm": "ohm"},
        "reference_mapping": references,
    }


def _difference(source, model, source_mask, model_mask, targets, reference):
    source_available = source_mask[targets] & source_mask[reference]
    prediction_available = model_mask[targets] & model_mask[reference]
    observed_delta = np.full(targets.shape, np.nan, dtype=np.float64)
    predicted_delta = np.full(targets.shape, np.nan, dtype=np.float64)
    observed_delta[source_available] = source[targets][source_available] - source[reference]
    predicted_delta[prediction_available] = model[targets][prediction_available] - model[reference]
    return observed_delta, predicted_delta, source_available, prediction_available


def build_cell_1_7d_difference_observation(
    observed: Mapping,
    predicted: Mapping,
    *,
    reference_voltages: Mapping,
    config: Mapping | None = None,
) -> dict:
    """Build raw-506 and mutually exclusive additive-difference-488 views."""
    contract = _load_config(config)
    if not isinstance(observed, Mapping) or not isinstance(predicted, Mapping):
        raise ValueError("observed and predicted must be mappings")
    if reference_voltages is None:
        raise ValueError("reference_voltages are required")
    if predicted.get("alignment_basis") != NOMINAL_REFERENCE_VOLTAGE_ALIGNMENT_BASIS:
        raise ValueError("prediction must use nominal-reference-voltage alignment")
    comparison = compare_cell_1_7d_candidate_prediction(
        observed, predicted, require_complete=False, reference_voltages=reference_voltages,
    )

    mc = np.asarray(observed["cycling_cycles"], dtype=np.int64)
    rc = np.asarray(observed["rpt_cycles"], dtype=np.int64)
    pc = np.asarray(observed["pulse_rpt_cycles"], dtype=np.int64)
    modes = np.asarray(observed["pulse_preparation_charge_c_rate"], dtype=np.float64)
    soc = np.asarray(observed["pulse_nominal_soc_targets_pct"], dtype=np.float64)
    source_soc = np.asarray(observed["pulse_actual_soc_targets_pct"], dtype=np.float64)
    qm = np.asarray(observed["cycling_discharge_capacity_ah"], dtype=np.float64)
    qr = np.asarray(observed["rpt_discharge_capacity_ah"], dtype=np.float64)
    rr = np.asarray(observed["pulse_resistance_ohm"], dtype=np.float64)
    masks = comparison["prediction_available"]
    mm = np.asarray(masks["cycling_discharge_capacity_ah"], dtype=bool)
    rm = np.asarray(masks["rpt_discharge_capacity_ah"], dtype=bool)
    pm = np.asarray(masks["pulse_resistance_ohm"], dtype=bool)
    qm_model = _float_values(predicted["cycling_discharge_capacity_ah"], mm, "cycling capacity")
    qr_model = _float_values(predicted["rpt_discharge_capacity_ah"], rm, "RPT capacity")
    rr_model = _pulse_values(predicted, pm)
    model_soc = _float_values(predicted["model_charge_normalized_soc_pct"], pm, "model SOC", allow_zero=True)
    source_masks = {
        "cycling_discharge_capacity_ah": np.ones(qm.shape, dtype=bool),
        "rpt_discharge_capacity_ah": np.ones(qr.shape, dtype=bool),
        "pulse_resistance_ohm": np.ones(rr.shape, dtype=bool),
    }

    mi = np.flatnonzero((mc >= 101) & (mc <= 500))
    ri = np.flatnonzero((rc >= 200) & (rc <= 500))
    pi = np.flatnonzero((pc >= 200) & (pc <= 400))
    raw_pm = pm[pi].copy()
    raw_pc = pc[pi]
    voltage = np.asarray(predicted["source_reference_voltage_v"], dtype=np.float64)
    raw = _pack(
        {
            "cycling_discharge_capacity_ah": qm[mi].copy(),
            "rpt_discharge_capacity_ah": qr[ri].copy(),
            "pulse_resistance_ohm": rr[pi].copy(),
        },
        {
            "cycling_discharge_capacity_ah": qm_model[mi].copy(),
            "rpt_discharge_capacity_ah": qr_model[ri].copy(),
            "pulse_resistance_ohm": rr_model[pi].copy(),
        },
        {
            "cycling_discharge_capacity_ah": source_masks["cycling_discharge_capacity_ah"][mi],
            "rpt_discharge_capacity_ah": source_masks["rpt_discharge_capacity_ah"][ri],
            "pulse_resistance_ohm": source_masks["pulse_resistance_ohm"][pi],
        },
        {
            "cycling_discharge_capacity_ah": mm[mi].copy(),
            "rpt_discharge_capacity_ah": rm[ri].copy(),
            "pulse_resistance_ohm": raw_pm,
        },
        {
            "cycling_discharge_capacity_ah": {"cycle": mc[mi].copy()},
            "rpt_discharge_capacity_ah": {"rpt_cycle": rc[ri].copy()},
            "pulse_resistance_ohm": {
                "rpt_cycle": np.broadcast_to(raw_pc[:, None, None], (3, 2, 17)).copy(),
                "preparation_charge_c_rate": np.broadcast_to(modes[None, :, None], (3, 2, 17)).copy(),
                "nominal_soc_target_pct": np.broadcast_to(soc[None, None, :], (3, 2, 17)).copy(),
                "source_actual_soc_target_pct": source_soc[pi].copy(),
                "model_charge_normalized_soc_pct": model_soc[pi].copy(),
                "model_minus_source_soc_response_pct": model_soc[pi] - source_soc[pi],
                "source_reference_voltage_v": voltage[pi].copy(),
            },
        },
        {"operation": "raw", "conditioning_rpt_cycle": 100, "rpt100_capacity_is_reference_only": True},
        506,
    )

    mt = np.flatnonzero((mc >= 102) & (mc <= 500))
    rt = np.flatnonzero((rc >= 200) & (rc <= 500))
    mr = int(np.flatnonzero(mc == 101)[0])
    qr0 = int(np.flatnonzero(rc == 100)[0])
    qmd, qmp, qms, qmm = _difference(qm, qm_model, source_masks["cycling_discharge_capacity_ah"], mm, mt, mr)
    qrd, qrp, qrs, qrm = _difference(qr, qr_model, source_masks["rpt_discharge_capacity_ah"], rm, rt, qr0)

    source_delta, model_delta, source_delta_mask, model_delta_mask = [], [], [], []
    coordinates = {key: [] for key in (
        "rpt_cycle", "preparation_charge_c_rate", "nominal_soc_target_pct", "reference_rpt_cycle",
        "source_actual_soc_target_pct", "reference_source_actual_soc_pct",
        "model_charge_normalized_soc_pct", "reference_model_charge_normalized_soc_pct",
        "model_minus_source_soc_response_pct", "reference_model_minus_source_soc_response_pct",
        "source_reference_voltage_v", "reference_source_reference_voltage_v",
    )}
    reference_mapping = {
        "m_capacity": {"reference_cycle": 101, "source_value": float(qm[mr]), "predicted_value": float(qm_model[mr]) if mm[mr] else float("nan"), "prediction_available": bool(mm[mr])},
        "rpt_capacity": {"reference_cycle": 100, "source_value": float(qr[qr0]), "predicted_value": float(qr_model[qr0]) if rm[qr0] else float("nan"), "prediction_available": bool(rm[qr0]), "independent_target": False},
    }
    pulse_references = {}
    for rate, reference_cycle, target_cycles in ((0.5, 100, (200, 300, 400)), (0.1, 200, (300, 400))):
        j = int(np.flatnonzero(modes == rate)[0])
        ref = int(np.flatnonzero(pc == reference_cycle)[0])
        pulse_references[str(rate)] = {
            "reference_cycle": reference_cycle,
            "source_values": rr[ref, j].copy(),
            "predicted_values": rr_model[ref, j].copy(),
            "source_available": np.ones(17, dtype=bool),
            "prediction_available": pm[ref, j].copy(),
            "source_actual_soc_target_pct": source_soc[ref, j].copy(),
            "model_charge_normalized_soc_pct": model_soc[ref, j].copy(),
        }
        for cycle in target_cycles:
            k = int(np.flatnonzero(pc == cycle)[0])
            sm = source_masks["pulse_resistance_ohm"][k, j] & source_masks["pulse_resistance_ohm"][ref, j]
            predm = pm[k, j] & pm[ref, j]
            source_delta.append(rr[k, j] - rr[ref, j])
            values = np.full(17, np.nan)
            values[predm] = rr_model[k, j, predm] - rr_model[ref, j, predm]
            model_delta.append(values)
            source_delta_mask.append(sm)
            model_delta_mask.append(predm)
            for key, value in (
                ("rpt_cycle", np.full(17, cycle)),
                ("preparation_charge_c_rate", np.full(17, rate)),
                ("nominal_soc_target_pct", soc),
                ("reference_rpt_cycle", np.full(17, reference_cycle)),
                ("source_actual_soc_target_pct", source_soc[k, j]),
                ("reference_source_actual_soc_pct", source_soc[ref, j]),
                ("model_charge_normalized_soc_pct", model_soc[k, j]),
                ("reference_model_charge_normalized_soc_pct", model_soc[ref, j]),
                ("model_minus_source_soc_response_pct", model_soc[k, j] - source_soc[k, j]),
                ("reference_model_minus_source_soc_response_pct", model_soc[ref, j] - source_soc[ref, j]),
                ("source_reference_voltage_v", voltage[k, j]),
                ("reference_source_reference_voltage_v", voltage[ref, j]),
            ):
                coordinates[key].append(np.asarray(value))
    pulse_delta = np.concatenate(source_delta)
    pulse_model_delta = np.concatenate(model_delta)
    pulse_source_mask = np.concatenate(source_delta_mask).astype(bool)
    pulse_model_mask = np.concatenate(model_delta_mask).astype(bool)
    pulse_coordinates = {key: np.concatenate(values) for key, values in coordinates.items()}
    reference_mapping.update({
        "pulse_r_0p5c": pulse_references["0.5"],
        "pulse_r_0p1c": pulse_references["0.1"],
    })
    difference = _pack(
        {"cycling_discharge_capacity_ah": qmd, "rpt_discharge_capacity_ah": qrd, "pulse_resistance_ohm": pulse_delta},
        {"cycling_discharge_capacity_ah": qmp, "rpt_discharge_capacity_ah": qrp, "pulse_resistance_ohm": pulse_model_delta},
        {"cycling_discharge_capacity_ah": qms, "rpt_discharge_capacity_ah": qrs, "pulse_resistance_ohm": pulse_source_mask},
        {"cycling_discharge_capacity_ah": qmm, "rpt_discharge_capacity_ah": qrm, "pulse_resistance_ohm": pulse_model_mask},
        {
            "cycling_discharge_capacity_ah": {"cycle": mc[mt].copy(), "reference_cycle": np.full(399, 101)},
            "rpt_discharge_capacity_ah": {"rpt_cycle": rc[rt].copy(), "reference_cycle": np.full(4, 100)},
            "pulse_resistance_ohm": pulse_coordinates,
        },
        reference_mapping,
        488,
    )
    return {
        "purpose": contract["purpose"],
        "default_representation": contract["default_representation"],
        "representations": {"raw_506": raw, "difference_488": difference},
        "pulse_alignment": {
            "alignment_basis": comparison["alignment_basis"],
            "reference_id": comparison["reference_id"],
            "source_matched": False,
            "source_sample_time_alignment_verified": False,
        },
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "likelihood_defined": False,
        "dataset_ready_for_training": False,
        "uncertainty_propagated": False,
        "mutually_exclusive_representations": True,
        "noise_model_defined": False,
        "covariance_defined": False,
        "training_authorized": False,
        "new_numerical_execution_authorized": False,
        "excluded_channels": ("LLI", "LAM_NE", "LAM_PE"),
    }


def build_source_difference_488(observations: Mapping) -> dict:
    """Build the source-side 488D difference from the frozen cell-1 snapshot.

    The layout is identical to :func:`build_cell_1_7d_difference_observation`, but
    only source values are used and no model prediction is required. This is the
    observed vector for identification; the summary operator is applied on top.
    """
    if observations.get("kind") != "joule_mj1_cell_1_7d_candidate_observations":
        raise ValueError("observations are not the frozen cell-1 7D snapshot")
    cycling = observations.get("cycling_capacity")
    rpt = observations.get("rpt_capacity")
    pulse = observations.get("pulse_resistance")
    if not all(isinstance(item, Mapping) for item in (cycling, rpt, pulse)):
        raise ValueError("observations must contain cycling, rpt and pulse mappings")

    cycles = np.asarray(cycling["cycle"], dtype=np.int64)
    if cycles.tolist() != list(range(101, 501)):
        raise ValueError("cycling cycles must be 101-500")
    capacity = np.asarray(cycling["discharge_capacity_ah"], dtype=np.float64)
    capacity_mask = np.asarray(cycling["available_mask"], dtype=bool)
    if capacity.shape != (400,) or capacity_mask.shape != (400,):
        raise ValueError("cycling capacity must have 400 entries")
    if not np.all(np.isfinite(capacity[capacity_mask])):
        raise ValueError("cycling capacity contains non-finite available entries")
    m_capacity = capacity[1:] - capacity[0]
    m_mask = capacity_mask[1:] & capacity_mask[0]

    rpt_cycles = np.asarray(rpt["rpt_cycle"], dtype=np.int64)
    if rpt_cycles.tolist() != [100, 200, 300, 400, 500]:
        raise ValueError("RPT cycles must be 100, 200, 300, 400, 500")
    rpt_capacity = np.asarray(rpt["discharge_capacity_ah"], dtype=np.float64)
    rpt_mask_source = np.asarray(rpt["available_mask"], dtype=bool)
    if rpt_capacity.shape != (5,) or rpt_mask_source.shape != (5,):
        raise ValueError("RPT capacity must have five entries")
    rpt_difference = rpt_capacity[1:] - rpt_capacity[0]
    rpt_mask = rpt_mask_source[1:] & rpt_mask_source[0]

    pulse_cycles = np.asarray(pulse["rpt_cycle"], dtype=np.int64)
    modes = np.asarray(pulse["preparation_charge_c_rate"], dtype=np.float64)
    resistance = np.asarray(pulse["resistance_ohm"], dtype=np.float64)
    pulse_mask = np.asarray(pulse["available_mask"], dtype=bool)
    if pulse_cycles.tolist() != [100, 200, 300, 400]:
        raise ValueError("pulse RPT cycles must be 100, 200, 300, 400")
    if not np.array_equal(modes, np.asarray([0.1, 0.5])):
        raise ValueError("pulse preparation modes must be [0.1, 0.5]")
    if resistance.shape != (4, 2, 17) or pulse_mask.shape != (4, 2, 17):
        raise ValueError("pulse resistance must be (4, 2, 17)")
    if not np.all(np.isfinite(resistance[pulse_mask])):
        raise ValueError("pulse resistance contains non-finite available entries")

    def pulse_block(mode_index: int, targets: Sequence[int], reference: int) -> tuple[np.ndarray, np.ndarray]:
        target_rows = [int(np.flatnonzero(pulse_cycles == cycle)[0]) for cycle in targets]
        reference_row = int(np.flatnonzero(pulse_cycles == reference)[0])
        values = np.concatenate([
            resistance[row, mode_index] - resistance[reference_row, mode_index]
            for row in target_rows
        ])
        masks = np.concatenate([
            pulse_mask[row, mode_index] & pulse_mask[reference_row, mode_index]
            for row in target_rows
        ])
        return values, masks

    pulse_0p5c, pulse_0p5c_mask = pulse_block(1, (200, 300, 400), 100)
    pulse_0p1c, pulse_0p1c_mask = pulse_block(0, (300, 400), 200)
    difference = np.concatenate([m_capacity, rpt_difference, pulse_0p5c, pulse_0p1c])
    mask = np.concatenate([m_mask, rpt_mask, pulse_0p5c_mask, pulse_0p1c_mask])
    if difference.shape != (488,) or mask.shape != (488,):
        raise ValueError("source difference does not match the registered 488D layout")
    return {
        "difference_488": difference,
        "mask_488": mask,
        "source_matched": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "likelihood_defined": False,
        "rpt500_pulse_in_target": False,
        "source_voltage_sample_is_verified_10s_endpoint": False,
    }
