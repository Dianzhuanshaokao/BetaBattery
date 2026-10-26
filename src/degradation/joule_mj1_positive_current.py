"""Experimental local elimination of the positive-electrode jtot auxiliary state.

This component is limited to PyBaMM 26.4.3, a full cell with a single positive
phase and particle size, symmetric Butler-Volmer main kinetics, and no positive
SEI, plating, or crack SEI. It is not wired into a default model or forward
entry point. It does not construct, parameterise, discretise, or solve a DFN.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from copy import deepcopy
import math
import numbers
from typing import Any

import numpy as np
import pybamm


_VERSION = "26.4.3"
_MAX_STATES = 512
_MAX_VARIABLES = 64
_DROP_VARIABLE = "Total positive electrode interfacial current density variable [A.m-2]"
_DROP_AVERAGE = "X-averaged total positive electrode interfacial current density variable [A.m-2]"
_MAIN_CURRENT = "Positive electrode interfacial current density [A.m-2]"
_MAIN_CURRENT_AVERAGE = "X-averaged positive electrode interfacial current density [A.m-2]"


class _PositiveCurrentSymmetricButlerVolmer(pybamm.interface.kinetics.SymmetricButlerVolmer):
    """Positive main kinetics with ``jtot = j_main`` substituted locally."""

    def get_coupled_variables(self, variables):
        coupled = super().get_coupled_variables(variables)
        try:
            main_current = coupled[_MAIN_CURRENT]
            average_current = coupled[_MAIN_CURRENT_AVERAGE]
        except KeyError as error:
            raise ValueError(
                "PyBaMM 26.4.3 positive main kinetics did not expose the expected current outputs"
            ) from error

        # Keep the former state-variable names as expression aliases. The
        # returned current is computed by the inherited symmetric BV method.
        coupled[_DROP_VARIABLE] = main_current
        coupled[_DROP_AVERAGE] = average_current
        return coupled


def _scope_error(detail: str) -> ValueError:
    return ValueError(f"positive-current candidate scope: {detail}")


def _require_supported_version() -> None:
    if pybamm.__version__ != _VERSION:
        raise _scope_error(f"requires PyBaMM {_VERSION}, found {pybamm.__version__}")


def _validate_options(options: Any) -> None:
    try:
        global_options = {
            "working electrode": options["working electrode"],
            "SEI film resistance": options["SEI film resistance"],
            "total interfacial current density as a state": options[
                "total interfacial current density as a state"
            ],
        }
        negative = options.negative
        positive = options.positive
        positive_options = {
            name: positive[name]
            for name in (
                "SEI",
                "lithium plating",
                "SEI on cracks",
                "particle phases",
                "particle size",
                "intercalation kinetics",
            )
        }
        negative_sei = negative["SEI"]
        electrode_types = options.electrode_types
    except (AttributeError, KeyError, TypeError) as error:
        raise _scope_error("incomplete BatteryModelOptions") from error

    if global_options != {
        "working electrode": "both",
        "SEI film resistance": "distributed",
        "total interfacial current density as a state": "true",
    }:
        raise _scope_error("requires a full cell with the original distributed-film jtot state")
    if (electrode_types.get("negative") != "porous"
            or electrode_types.get("positive") != "porous"):
        raise _scope_error("requires two porous electrodes")
    if negative_sei == "none":
        raise _scope_error("requires the negative distributed-film submodel to remain active")
    if positive_options != {
        "SEI": "none",
        "lithium plating": "none",
        "SEI on cracks": "false",
        "particle phases": "1",
        "particle size": "single",
        "intercalation kinetics": "symmetric Butler-Volmer",
    }:
        raise _scope_error(
            "requires a single positive phase/size, symmetric BV, and no positive side reactions"
        )


def make_positive_current_candidate(
    param: Any, options: Any,
) -> _PositiveCurrentSymmetricButlerVolmer:
    """Create the positive main-kinetics submodel with a private option copy.

    Only this submodel's options copy sets film resistance to ``none`` and the
    auxiliary ``jtot`` state to ``false``. The model's shared options, negative
    interface, parameters, OCP, exchange-current function, and BV law are not
    modified.
    """
    _require_supported_version()
    _validate_options(options)
    local_options = deepcopy(options)
    local_options["SEI film resistance"] = "none"
    local_options["total interfacial current density as a state"] = "false"

    return _PositiveCurrentSymmetricButlerVolmer(
        param,
        "positive",
        "lithium-ion main",
        local_options,
        phase="primary",
    )


def replace_positive_current_submodel(model: Any) -> _PositiveCurrentSymmetricButlerVolmer:
    """Replace only ``positive primary interface`` on an unbuilt model.

    Call this explicitly after constructing a compatible model but before any
    build, parameter processing, or discretisation. This function never builds
    or otherwise prepares the model itself.
    """
    _require_supported_version()
    if (getattr(model, "_built", None) is not False
            or getattr(model, "is_discretised", None) is not False
            or getattr(model, "_variables_processed", False)
            or getattr(model, "is_parameterised", False)):
        raise ValueError("positive-current replacement requires an unbuilt, undiscretised model")
    submodels = getattr(model, "submodels", None)
    if not isinstance(submodels, MutableMapping):
        raise ValueError("positive-current replacement requires a mutable model.submodels mapping")
    key = "positive primary interface"
    existing = submodels.get(key)
    if not isinstance(existing, pybamm.interface.kinetics.SymmetricButlerVolmer):
        raise _scope_error(f"model has no symmetric-BV {key!r} submodel")
    options = getattr(model, "options", None)
    if options is None or getattr(existing, "options", None) is not options:
        raise _scope_error("positive submodel does not share the model's original options object")

    replacement = make_positive_current_candidate(existing.param, options)
    submodels[key] = replacement
    return replacement


def _count(value: Any, label: str) -> int:
    if (isinstance(value, bool) or not isinstance(value, numbers.Integral)
            or not 0 < int(value) <= _MAX_STATES):
        raise ValueError(f"{label} state_count is invalid or exceeds the state bound")
    return int(value)


def _slice_ranges(entry: Mapping[str, Any], state_count: int, label: str) -> list[tuple[int, int]]:
    parts = entry.get("slices")
    if not isinstance(parts, list) or not parts:
        raise ValueError(f"{label} y_slices entry has no slices")
    ranges = []
    for part in parts:
        if not isinstance(part, Mapping):
            raise ValueError(f"{label} y_slices contains an invalid slice")
        start, stop, step = part.get("start"), part.get("stop"), part.get("step")
        if (isinstance(start, bool) or not isinstance(start, numbers.Integral)
                or isinstance(stop, bool) or not isinstance(stop, numbers.Integral)
                or step not in (None, 1)
                or not 0 <= int(start) < int(stop) <= state_count):
            raise ValueError(f"{label} y_slices contains an invalid range")
        ranges.append((int(start), int(stop)))
    ordered_ranges = sorted(ranges)
    if any(left[1] > right[0] for left, right in zip(ordered_ranges, ordered_ranges[1:])):
        raise ValueError(f"{label} y_slices overlap within a variable")
    return ranges


def _validated_metadata(
    metadata: Any,
    label: str,
) -> tuple[int, dict[str, tuple[dict[str, Any], list[tuple[int, int]]]]]:
    if not isinstance(metadata, Mapping) or metadata.get("available") is not True:
        raise ValueError(f"{label} model metadata is unavailable")
    if ("state_count_error" in metadata or "y_slices_error" in metadata
            or metadata.get("y_slices_truncated") is not False):
        raise ValueError(f"{label} model metadata is incomplete or truncated")
    state_count = _count(metadata.get("state_count"), label)
    entries = metadata.get("y_slices")
    if not isinstance(entries, list) or not entries or len(entries) > _MAX_VARIABLES:
        raise ValueError(f"{label} y_slices are unavailable or over the variable bound")

    by_name = {}
    covered = np.zeros(state_count, dtype=np.bool_)
    for entry in entries:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            raise ValueError(f"{label} y_slices contain an unnamed variable")
        name = entry["name"]
        if name in by_name:
            raise ValueError(f"{label} y_slices contain duplicate variable names")
        for field in ("scale", "reference"):
            reported = entry.get(field)
            if not isinstance(reported, Mapping) or reported.get("available") is not True:
                raise ValueError(f"{label} {name!r} has unavailable {field} metadata")
            value = reported.get("value")
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(float(value))):
                raise ValueError(f"{label} {name!r} has invalid {field} metadata")
        ranges = _slice_ranges(entry, state_count, label)
        for start, stop in ranges:
            covered[start:stop] = True
        by_name[name] = (entry, ranges)

    if not covered.all():
        raise ValueError(f"{label} y_slices do not cover the complete state vector")
    return state_count, by_name


def _reported_value(entry: Mapping[str, Any], field: str) -> float:
    return float(entry[field]["value"])


def project_positive_current_state(
    values: Any,
    source_metadata: Any,
    target_metadata: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project a vector by removing only the named positive ``jtot`` state.

    The metadata must use the existing ``model_metadata`` shape with
    ``state_count`` and named ``y_slices`` carrying scale/reference records.
    This is only an array mapping: the caller must separately verify matching
    accepted-state provenance and the physical/model contract. It cannot grant
    acceptance to a failure capture or make an unqualified state resumable.
    """
    source_count, source = _validated_metadata(source_metadata, "source")
    target_count, target = _validated_metadata(target_metadata, "target")
    vector = np.asarray(values)
    if vector.size != source_count:
        raise ValueError("values length does not match source state_count")
    if (vector.ndim != 1 or vector.dtype.kind not in {"f", "i", "u"}
            or vector.dtype.itemsize > 8 or not np.isfinite(vector).all()):
        raise ValueError("values must be a finite one-dimensional numeric source state vector")
    if _DROP_VARIABLE not in source:
        raise ValueError(
            "source metadata must contain exactly one removable positive-current state"
        )
    if _DROP_VARIABLE in target:
        raise ValueError("target metadata must not contain the removed positive-current state")
    if set(target) != set(source) - {_DROP_VARIABLE}:
        raise ValueError(
            "target variable names must equal source names minus the one positive-current state"
        )

    _, drop_ranges = source[_DROP_VARIABLE]
    drop_width = sum(stop - start for start, stop in drop_ranges)
    if target_count != source_count - drop_width:
        raise ValueError(
            "target state_count does not match the removed positive-current slice width"
        )

    dropped_mask = np.zeros(source_count, dtype=np.bool_)
    for start, stop in drop_ranges:
        dropped_mask[start:stop] = True
    for name, (_, ranges) in source.items():
        if name == _DROP_VARIABLE:
            continue
        for start, stop in ranges:
            if dropped_mask[start:stop].any():
                raise ValueError("positive-current state slices overlap a preserved variable")

    source_index_for_target = np.full(target_count, -1, dtype=np.int64)
    mapped_count = 0
    for name, (target_entry, target_ranges) in target.items():
        source_entry, source_ranges = source[name]
        for field in ("scale", "reference"):
            if _reported_value(source_entry, field) != _reported_value(target_entry, field):
                raise ValueError(f"{name!r} changed {field} metadata")
        source_widths = [stop - start for start, stop in source_ranges]
        target_widths = [stop - start for start, stop in target_ranges]
        if source_widths != target_widths:
            raise ValueError(f"{name!r} changed state width or slice grouping")
        for (source_start, source_stop), (target_start, target_stop) in zip(
            source_ranges, target_ranges, strict=True,
        ):
            source_indices = np.arange(source_start, source_stop)
            target_indices = source_index_for_target[target_start:target_stop]
            target_written = target_indices >= 0
            if target_written.any() and not np.array_equal(
                target_indices[target_written], source_indices[target_written],
            ):
                raise ValueError("overlapping target slices map to inconsistent source indices")
            source_index_for_target[target_start:target_stop] = source_indices
        mapped_count += 1
    if not np.array_equal(np.sort(source_index_for_target), np.flatnonzero(~dropped_mask)):
        raise ValueError("target mapping must preserve every remaining source index exactly once")
    output = vector[source_index_for_target].copy()

    dropped_indices = [
        index
        for start, stop in drop_ranges
        for index in range(start, stop)
    ]
    return output, {
        "source_state_count": source_count,
        "target_state_count": target_count,
        "dropped_variable": _DROP_VARIABLE,
        "dropped_width": drop_width,
        "dropped_source_ranges": [
            {"start": start, "stop": stop} for start, stop in drop_ranges
        ],
        "dropped_source_indices": dropped_indices,
        "mapped_variable_count": mapped_count,
        "source_index_for_target": source_index_for_target.tolist(),
        "state_provenance_verified": False,
    }
