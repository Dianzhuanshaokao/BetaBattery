"""Training-input adapter for the endpoint-conditioned 11D SBI dataset.

What this module does
---------------------
The registered SBI_0.1C estimator consumes one 200D observation per row: the
row-major flattened ``(100, 2)`` float32 CC-CV Q-V encoding. Endpoint-conditioned
rows additionally carry the registered native-condition feature vector produced
by ``joule_mj1_endpoint_sbi_dataset``.

This adapter concatenates those two blocks in one documented order::

    x = [ Q-V 200D (row-major over (100, 2)) | effective condition features ]

giving a ``200 + condition_dim`` float32 estimator input per row. The 11D theta
axis, the split, and the SNPE/NSF round-0 recipe are inherited unchanged. The
measured endpoint Q-V retained by the dataset is *not* a training observation.

What this module does not do
----------------------------
It does not train a flow, sample a posterior, choose a likelihood/noise model,
run PyBaMM/P2D, or decide a training budget. It also never fills missing
condition features: a column that is NaN for every row is undefined (for
example an unavailable SOC-zero anchor), a zero-variance column carries no
conditioning information, and both are dropped before assembly. A partially
missing column is rejected rather than zero-filled, interpolated or borrowed.
The effective condition width may therefore be zero, leaving the registered
200D Q-V encoding as the whole input.

The old ``simulation_dataset_complete`` manifest belongs to the independent-prior
SBI_0.1C dataset and is rejected here; its observation is 200D and has no
native-condition block.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

import numpy as np

from identification_11d.endpoint_sbi import (
    ENDPOINT_OBSERVATION_DTYPE,
    ENDPOINT_OBSERVATION_SHAPE,
)
from identification_11d.endpoint_dataset import (
    CONDITION_FEATURE_NAMES,
    ENDPOINT_SBI_DATASET_STATUS,
    ENDPOINT_SBI_EXPERIMENT,
    EndpointSbiDataset,
)
from identification_11d.startpoint_prior import domain_diagnostics, validate_prior


QV_OBSERVATION_DIM = 200
CONDITION_DIM = len(CONDITION_FEATURE_NAMES)
ENDPOINT_OBSERVATION_DIM = QV_OBSERVATION_DIM + CONDITION_DIM
# The 24D scalar summary belongs to the legacy single-endpoint dataset adapter.
FULL_NATIVE_CONDITION_DIM = 188
FULL_NATIVE_CONDITION_SCHEMA = "full_native_endpoint_v1"
PROJECTED_NATIVE_CONDITION_SCHEMA = "projected_native_endpoint_v1"
# ``startpoint_training.DATASET_STATUS``; repeated here so the adapter does not
# import the torch/sbi training module just to reject the old manifest.
SBI_0P1C_200D_DATASET_STATUS = "simulation_dataset_complete"


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a non-negative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return result


def _validate_condition_axis(
    condition_dim: int,
    *,
    names: Sequence[str] | None,
    units: Sequence[str] | None,
    blocks: Sequence[Mapping[str, Any]] | None,
    schema: str | None,
) -> None:
    if names is not None:
        names = tuple(names)
        if (
            len(names) != condition_dim
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != condition_dim
        ):
            raise ValueError("condition_feature_names must uniquely name every condition axis")
    if units is not None:
        units = tuple(units)
        if len(units) != condition_dim or any(not isinstance(unit, str) or not unit for unit in units):
            raise ValueError("condition_feature_units must name every condition axis")
    if blocks is not None:
        blocks = tuple(blocks)
        if any(not isinstance(block, Mapping) for block in blocks):
            raise ValueError("condition_blocks must be a sequence of mappings")
        for block in blocks:
            if not isinstance(block.get("name"), str) or not block["name"]:
                raise ValueError("condition_blocks require nonempty names")
            start, stop = block.get("start"), block.get("stop")
            if (
                isinstance(start, bool) or not isinstance(start, Integral)
                or isinstance(stop, bool) or not isinstance(stop, Integral)
                or int(start) < 0 or int(stop) <= int(start) or int(stop) > condition_dim
            ):
                raise ValueError("condition_blocks must carry valid [start, stop) ranges")

    if schema == PROJECTED_NATIVE_CONDITION_SCHEMA:
        if condition_dim < 1 or condition_dim > FULL_NATIVE_CONDITION_DIM:
            raise ValueError("projected_native_endpoint_v1 requires 1 <= condition_dim <= 188")
        if names is None or units is None or not blocks:
            raise ValueError("projected_native_endpoint_v1 requires names, units, and block metadata")
    elif condition_dim > CONDITION_DIM:
        if condition_dim != FULL_NATIVE_CONDITION_DIM or schema != FULL_NATIVE_CONDITION_SCHEMA:
            raise ValueError("expanded condition axes require the registered 188D full-native schema")
        if names is None or units is None or not blocks:
            raise ValueError("the 188D full-native schema requires names, units, and block metadata")
    elif schema == FULL_NATIVE_CONDITION_SCHEMA:
        if condition_dim != FULL_NATIVE_CONDITION_DIM:
            raise ValueError("full_native_endpoint_v1 requires exactly 188 condition axes")
        if names is None or units is None or not blocks:
            raise ValueError("the 188D full-native schema requires names, units, and block metadata")


def build_endpoint_training_inputs(dataset, *, prior_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return endpoint-conditioned ``(theta, x)`` train/validation pairs.

    ``dataset`` must be a published :class:`EndpointSbiDataset`. The returned
    ``x`` blocks are ``[200D Q-V | effective condition features]`` in that
    order. An all-NaN or zero-variance condition column is dropped, so the
    width is ``200 + condition_dim`` and may be exactly 200D. The theta copies
    are float32 for the existing trainer, but their physical domain is checked
    in float64 before any conversion.
    """
    if isinstance(dataset, Mapping):
        if dataset.get("status") == SBI_0P1C_200D_DATASET_STATUS:
            raise ValueError(
                "the 200D SBI_0.1C simulation_dataset_complete manifest is not an "
                "endpoint-conditioned dataset"
            )
        raise TypeError("dataset must be an EndpointSbiDataset, not a mapping")
    if not isinstance(dataset, EndpointSbiDataset):
        raise TypeError("dataset must be an EndpointSbiDataset")
    if not isinstance(prior_config, Mapping):
        raise TypeError("prior_config must be a mapping")
    validate_prior(prior_config)
    registered_names = tuple(
        parameter["name"] for parameter in prior_config["prior"]["parameters"]
    )

    metadata = dataset.metadata
    if not isinstance(metadata, Mapping):
        raise TypeError("dataset metadata must be a mapping")
    status = metadata.get("status")
    if status == SBI_0P1C_200D_DATASET_STATUS:
        raise ValueError(
            "the 200D SBI_0.1C simulation_dataset_complete manifest is not an "
            "endpoint-conditioned dataset"
        )
    if status != ENDPOINT_SBI_DATASET_STATUS:
        raise ValueError(
            f"dataset manifest status {status!r} is not "
            f"{ENDPOINT_SBI_DATASET_STATUS!r}"
        )
    if metadata.get("experiment") != ENDPOINT_SBI_EXPERIMENT:
        raise ValueError("dataset manifest does not declare the endpoint SBI experiment")

    candidate_ids = np.asarray(dataset.candidate_ids)
    if (
        candidate_ids.ndim != 1
        or candidate_ids.size < 1
        or candidate_ids.dtype != np.int64
    ):
        raise ValueError("candidate_ids must be a non-empty one-dimensional int64 array")
    if np.any(np.diff(candidate_ids) <= 0):
        raise ValueError("candidate_ids must be strictly increasing")
    count = int(candidate_ids.size)

    observations = np.asarray(dataset.observations)
    if observations.shape != (count, *ENDPOINT_OBSERVATION_SHAPE):
        raise ValueError(f"observations must have shape {(count, *ENDPOINT_OBSERVATION_SHAPE)}")
    if observations.dtype != ENDPOINT_OBSERVATION_DTYPE:
        raise ValueError("observations must be float32")
    if not np.isfinite(observations).all():
        raise ValueError("observations must contain only finite values")

    condition_names = tuple(dataset.condition_feature_names)
    if condition_names != CONDITION_FEATURE_NAMES:
        raise ValueError(
            "condition_feature_names do not match the registered 24D native-condition order"
        )
    try:
        features = np.asarray(dataset.condition_features, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("condition_features must be a numeric array") from exc
    if features.shape != (count, CONDITION_DIM):
        raise ValueError(f"condition_features must have shape {(count, CONDITION_DIM)}")
    if np.isinf(features).any():
        raise ValueError("condition_features may be finite or NaN, never infinite")
    nan_mask = np.isnan(features)
    all_nan = nan_mask.all(axis=0)
    partial_nan = nan_mask.any(axis=0) & ~all_nan
    if partial_nan.any():
        raise ValueError(
            "condition_features contain a partially missing column; the NaN policy "
            "only permits dropping a column that is undefined for every row, never "
            "zero-filling, interpolating or borrowing"
        )
    # A column that is zero-variance (within float noise) carries no conditioning
    # information. Keeping it with raw values would let a huge constant offset
    # dominate an unnormalised embedding; drop it rather than fill or normalise.
    drop = all_nan.copy()
    constant = np.zeros_like(all_nan)
    if (~drop).any():
        values = features[:, ~drop]
        scale = np.max(np.abs(values), axis=0)
        spread = np.ptp(values, axis=0)
        constant[~drop] = spread <= 1e-12 * np.maximum(1.0, scale)
        drop |= constant
    effective_names = tuple(
        name for name, keep in zip(condition_names, ~drop, strict=True) if keep
    )
    constant_names = tuple(
        name for name, is_constant in zip(condition_names, constant, strict=True)
        if is_constant
    )
    dropped_names = tuple(
        name for name, is_dropped in zip(condition_names, drop, strict=True) if is_dropped
    )
    features = np.ascontiguousarray(features[:, ~drop], dtype=np.float64)
    effective_condition_dim = len(effective_names)

    theta = np.asarray(dataset.sampling_coordinates, dtype=np.float64)
    if theta.shape != (count, 11) or not np.isfinite(theta).all():
        raise ValueError("sampling_coordinates must be a finite (N, 11) array")
    parameter_names = tuple(dataset.parameter_names)
    if parameter_names != registered_names:
        raise ValueError("dataset theta axis does not match the registered 11D prior order")
    manifest_names = metadata.get("parameter_names")
    if manifest_names is not None and tuple(manifest_names) != registered_names:
        raise ValueError("dataset manifest parameter_names do not match the registered 11D prior")

    train_ids = np.asarray(dataset.train_ids)
    validation_ids = np.asarray(dataset.validation_ids)
    for name, ids in (("train_ids", train_ids), ("validation_ids", validation_ids)):
        if ids.ndim != 1 or ids.dtype != np.int64:
            raise ValueError(f"{name} must be a one-dimensional int64 array")
        if ids.size < 1:
            raise ValueError(
                f"{name} must be non-empty; the endpoint training adapter needs both "
                "a train and a validation split"
            )
    if np.intersect1d(train_ids, validation_ids).size:
        raise ValueError("train and validation candidate IDs overlap")

    train_rows = dataset.train_rows()
    validation_rows = dataset.validation_rows()
    for split_name, rows in (
        ("training", train_rows),
        ("validation", validation_rows),
    ):
        domain = domain_diagnostics(theta[rows], prior_config)
        if not domain["valid"].all():
            raise ValueError(
                f"endpoint {split_name} theta left the registered 11D physical domain"
            )

    flat = np.ascontiguousarray(
        observations.reshape(count, QV_OBSERVATION_DIM), dtype=np.float32
    )
    condition32 = np.ascontiguousarray(features, dtype=np.float32)
    x_all = np.ascontiguousarray(
        np.concatenate((flat, condition32), axis=1), dtype=np.float32
    )
    effective_input_dim = QV_OBSERVATION_DIM + effective_condition_dim
    if x_all.shape != (count, effective_input_dim):
        raise ValueError("assembled endpoint input has the wrong width")
    if not np.isfinite(x_all).all():
        raise ValueError(
            "condition features contain a non-finite value after dropping "
            "undefined columns; no fill is permitted"
        )

    adapter_metadata = {
        "adapter": "joule_mj1_endpoint_sbi_training",
        "dataset_status": status,
        "dataset_experiment": metadata.get("experiment"),
        "candidate_count": count,
        "train_count": int(train_ids.size),
        "validation_count": int(validation_ids.size),
        "parameter_names": list(registered_names),
        "theta_axis": (
            "11D registered sampling coordinates; train/validation copies are "
            "float32 and the physical domain is checked in float64"
        ),
        "observation_shape": list(ENDPOINT_OBSERVATION_SHAPE),
        "observation_dtype": "float32",
        "observation_dim": QV_OBSERVATION_DIM,
        "condition_dim": effective_condition_dim,
        "condition_feature_names": list(effective_names),
        "dropped_condition_features": list(dropped_names),
        "constant_condition_features": list(constant_names),
        "input_dim": effective_input_dim,
        "input_assembly": (
            "row-major flattened (100, 2) CC-CV Q-V (200D)"
            + (
                f" followed by the {effective_condition_dim}D effective "
                "native-condition features in CONDITION_FEATURE_NAMES order"
                if effective_condition_dim
                else "; the native-condition block was dropped because every "
                "column is undefined or zero-variance"
            )
        ),
        "condition_feature_nan_total": 0,
        "condition_feature_nan_total_before_drop": int(nan_mask.sum()),
        "condition_feature_drop_policy": (
            "a condition column that is NaN for every row is dropped as undefined; "
            "a zero-variance column (within float tolerance) is dropped because it "
            "carries no conditioning information; a partially missing column is "
            "rejected; no zero-fill, interpolation or borrowing is used"
        ),
        "physics_domain_checked": True,
        "measured_condition_qv_used_for_training": False,
        "measured_condition_qv_is_not_training_x": True,
        "parameter_truth_available": False,
        "posterior_generated": False,
        "training_started": False,
        "scientific_acceptance": False,
    }
    return {
        "theta_train": np.ascontiguousarray(theta[train_rows], dtype=np.float32),
        "x_train": np.ascontiguousarray(x_all[train_rows], dtype=np.float32),
        "theta_validation": np.ascontiguousarray(
            theta[validation_rows], dtype=np.float32
        ),
        "x_validation": np.ascontiguousarray(
            x_all[validation_rows], dtype=np.float32
        ),
        "train_ids": train_ids.copy(),
        "validation_ids": validation_ids.copy(),
        "condition_feature_names": effective_names,
        "condition_dim": effective_condition_dim,
        "dropped_condition_features": dropped_names,
        "constant_condition_features": constant_names,
        "metadata": adapter_metadata,
    }


def build_endpoint_network_spec(
    base_spec: Mapping[str, Any], *, condition_dim: int | None = None,
    condition_feature_names: Sequence[str] | None = None,
    condition_feature_units: Sequence[str] | None = None,
    condition_blocks: Sequence[Mapping[str, Any]] | None = None,
    condition_schema: str | None = None,
) -> dict[str, Any]:
    """Adapt the registered SNPE/NSF spec to the endpoint observation width.

    Legacy single-endpoint calls may pass the effective 24D-summary width after
    undefined/constant columns are dropped. Full-native shared models pass the
    separately registered 188D feature names, units, blocks and schema. In both
    cases the estimator input is ``200 + condition_dim``; the Q-V block itself
    remains unchanged.
    The base mapping is copied, never mutated. Only the observation width fields
    change: the FC embedding input and the recorded ``observation_dim``. The
    flow width/depth, z-scoring and theta parameter count are inherited.
    """
    if not isinstance(base_spec, Mapping):
        raise TypeError("base_spec must be a mapping")
    if condition_dim is None:
        condition_dim = CONDITION_DIM
    condition_dim = _nonnegative_int(condition_dim, "condition_dim")
    names = None if condition_feature_names is None else tuple(condition_feature_names)
    units = None if condition_feature_units is None else tuple(condition_feature_units)
    blocks = None if condition_blocks is None else tuple(condition_blocks)
    _validate_condition_axis(
        condition_dim, names=names, units=units, blocks=blocks, schema=condition_schema
    )
    input_dim = QV_OBSERVATION_DIM + condition_dim
    embedding = base_spec.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("base_spec must declare the observation embedding")
    kind = embedding.get("kind")
    if kind not in {"fc", "endpoint_dual_stream"}:
        raise ValueError(f"unsupported embedding kind: {kind!r}")
    base_input = (
        embedding.get("input_dim")
        if kind == "fc"
        else embedding.get("input_dim", QV_OBSERVATION_DIM)
    )
    if (
        isinstance(base_input, (bool, np.bool_))
        or not isinstance(base_input, Integral)
        or int(base_input) != QV_OBSERVATION_DIM
    ):
        raise ValueError(
            "base_spec must consume the registered 200D flattened Q-V encoding"
        )
    base_observation = base_spec.get("observation_dim", base_input)
    if base_observation != QV_OBSERVATION_DIM:
        raise ValueError(
            "base_spec observation_dim must be the registered 200D Q-V dimension"
        )
    if base_spec.get("z_score_x", "none") != "none":
        raise ValueError("the registered SNPE/NSF recipe requires z_score_x='none'")
    if base_spec.get("z_score_theta", "independent") != "independent":
        raise ValueError(
            "the registered SNPE/NSF recipe requires z_score_theta='independent'"
        )
    if base_spec.get("parameter_count", 11) != 11:
        raise ValueError("the endpoint adapter retains the registered 11D theta axis")

    spec = dict(base_spec)
    spec["embedding"] = dict(embedding)
    spec["embedding"]["input_dim"] = input_dim
    spec["observation_dim"] = input_dim
    spec["condition_dim"] = condition_dim
    if names is not None:
        spec["condition_feature_names"] = list(names)
    if units is not None:
        spec["condition_feature_units"] = list(units)
    if blocks is not None:
        spec["condition_blocks"] = [dict(block) for block in blocks]
    if condition_schema is not None:
        spec["condition_schema"] = condition_schema
    spec["input_assembly"] = (
        "row-major flattened (100, 2) CC-CV Q-V (200D)"
        + (
            f" followed by the {condition_dim}D effective native-condition "
            "features in CONDITION_FEATURE_NAMES order"
            if condition_dim
            else "; the native-condition block was dropped because every "
            "column is undefined or zero-variance"
        )
    )
    if condition_schema == FULL_NATIVE_CONDITION_SCHEMA:
        spec["input_assembly"] = (
            "registered row-major Q-V 200D followed by the frozen train-cell-"
            "standardized full-native 188D condition block"
        )
    elif condition_schema == PROJECTED_NATIVE_CONDITION_SCHEMA:
        spec["input_assembly"] = (
            "registered row-major Q-V 200D followed by the frozen train-cell-"
            f"projected {condition_dim}D native condition block"
        )
    return spec


def build_endpoint_network_builder(spec: Mapping[str, Any]):
    """Return the existing sbi network builder configured for the endpoint width.

    This only constructs the estimator closure; it performs no training. The
    builder is the same ``identification_11d.startpoint_posterior.build_network_builder``
    used by the registered SBI_0.1C recipe, with the FC embedding widened to
    ``200 + condition_dim`` by :func:`build_endpoint_network_spec`. A 188D
    full-native condition is accepted only with its named schema/axis metadata;
    the legacy 200D/224D artifacts remain valid.
    """
    if not isinstance(spec, Mapping):
        raise TypeError("spec must be a mapping")
    embedding = spec.get("embedding")
    if not isinstance(embedding, Mapping):
        raise ValueError("spec must declare the observation embedding")
    if embedding.get("kind") not in {"fc", "endpoint_dual_stream"}:
        raise ValueError(f"unsupported embedding kind: {embedding.get('kind')!r}")
    observation_dim = spec.get("observation_dim")
    condition_dim = spec.get("condition_dim")
    if (
        isinstance(condition_dim, (bool, np.bool_))
        or not isinstance(condition_dim, Integral)
        or int(condition_dim) < 0
    ):
        raise ValueError("spec must record a nonnegative condition_dim")
    _validate_condition_axis(
        int(condition_dim),
        names=spec.get("condition_feature_names"),
        units=spec.get("condition_feature_units"),
        blocks=spec.get("condition_blocks"),
        schema=spec.get("condition_schema"),
    )
    expected_dim = QV_OBSERVATION_DIM + int(condition_dim)
    if observation_dim != expected_dim:
        raise ValueError(
            f"the endpoint network builder requires observation_dim={expected_dim}"
        )
    if embedding.get("input_dim") != observation_dim:
        raise ValueError(
            "the endpoint network builder requires embedding input_dim="
            f"{expected_dim}"
        )
    from identification_11d.startpoint_posterior import build_network_builder

    return build_network_builder(spec)
