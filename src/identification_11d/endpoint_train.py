"""Endpoint-conditioned 11D SBI trainer and sampler.

What this module does
---------------------
It is the remaining code path after the endpoint dataset factory
(``joule_mj1_endpoint_sbi_dataset``) and the endpoint input adapter
(``joule_mj1_endpoint_sbi_training``): it trains the same SNPE/NSF estimator on
the documented input::

    x = [ Q-V 200D (row-major over (100, 2)) | effective condition features ]

The 11D ``theta`` axis, the seeded 90/10 split, and the round-0 SNPE-C objective
are inherited unchanged. The registered SBI_0.1C recipe in
``configs/sbi_0p1c_posterior.json`` is read, never edited: the flow width/depth,
learning rate, batch size, clip norm, epoch count and seed are reused, and the
only geometric change is that :func:`build_endpoint_network_spec` widens the FC
embedding from 200D to ``200 + condition_dim``.

What this module does not do
----------------------------
* It never runs PyBaMM/P2D, maps a native state, or reads measured Q-V. The
  dataset rows are model forwards produced elsewhere.
* It does not create a parameter truth, a scientific verdict, or an acceptance
  threshold. The published report keeps ``parameter_truth_available=false``,
  ``posterior_generated=true``, ``scientific_acceptance=false`` and
  ``verdict_emitted=false``.
* It does not plan a training budget, choose a noise/likelihood model, or decide
  the formal dataset size. ``epochs``/``device``/``seed`` are explicit caller
  inputs and are recorded, not gate-checked.

Publication
-----------
The run root appears only after the final epoch returns: artifacts are written to
a staging directory and renamed into place, and an existing run root is never
overwritten. A non-finite training input or loss is rejected rather than filled
or clipped; the adapter's NaN policy (drop an all-NaN condition column, reject a
partially missing one, never zero-fill) is preserved.

Sampling
--------
:class:`EndpointSbiPosterior` is a thin region-aware wrapper around sbi's
``DirectPosterior`` for the endpoint condition. Every condition is dimension-checked
before it reaches the flow, exactly one ``log_prob`` value is returned per
``(theta, x)`` pair, and the registered joint physical region (box AND geometry
AND joint OCV) is applied as a post-filter, never as clipping.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np

from identification_11d.endpoint_dataset import EndpointSbiDataset
from identification_11d.endpoint_training import (
    ENDPOINT_OBSERVATION_DIM,
    FULL_NATIVE_CONDITION_DIM,
    FULL_NATIVE_CONDITION_SCHEMA,
    PROJECTED_NATIVE_CONDITION_SCHEMA,
    QV_OBSERVATION_DIM,
    build_endpoint_network_builder,
    build_endpoint_network_spec,
    build_endpoint_training_inputs,
)
from data_processing.mj1_raw_qv import validate_output_root
from identification_11d.startpoint_posterior import (
    CONDITION_CHUNK,
    DEFAULT_MAX_SAMPLING_TIME,
    build_prior,
    physical_domain_mask,
)
from identification_11d.startpoint_prior import validate_prior
from identification_11d.startpoint_training import train_flow


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_CONFIG = ROOT / "configs" / "sbi_0p1c_posterior.json"
TRAINING_SCOPE = "joule_mj1_endpoint_sbi_training"
EXPERIMENT = "SBI_endpoint_conditioned"
TRAINING_STATUS = "training_complete"
ARTIFACT_NAMES = ("estimator.pt", "estimator_spec.json", "training_report.json", "manifest.json")
REQUIRED_RECIPE_FIELDS = (
    "max_num_epochs",
    "training_batch_size",
    "learning_rate",
    "clip_max_norm",
    "seed",
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


def _positive_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a positive real value")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive real value")
    return result


def _validate_training_recipe(training: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the registered training block without changing its values."""
    if not isinstance(training, Mapping):
        raise TypeError("training must be a mapping")
    missing = [name for name in REQUIRED_RECIPE_FIELDS if name not in training]
    if missing:
        raise ValueError(f"training recipe is missing fields: {missing}")
    recipe = {
        "max_num_epochs": _positive_int(training["max_num_epochs"], "max_num_epochs"),
        "training_batch_size": _positive_int(
            training["training_batch_size"], "training_batch_size"
        ),
        "learning_rate": _positive_real(training["learning_rate"], "learning_rate"),
        "clip_max_norm": _positive_real(training["clip_max_norm"], "clip_max_norm"),
        "seed": _nonnegative_int(training["seed"], "seed"),
    }
    device = training.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("training device must be 'cpu' or 'cuda'")
    recipe["device"] = device
    return recipe


def load_registered_training_recipe(
    path: str | Path = DEFAULT_TRAINING_CONFIG,
) -> dict[str, Any]:
    """Return the registered SBI_0.1C ``flow`` and ``training`` blocks, unmodified.

    The endpoint trainer reuses the registered recipe rather than registering a
    second one; reading it here keeps a single authoritative source and avoids a
    copied-and-drifting constant. The returned ``flow`` block is the correct
    ``base_spec`` for :func:`build_endpoint_network_spec`.
    """
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    flow = config.get("flow")
    training = config.get("training")
    if not isinstance(flow, Mapping) or not isinstance(training, Mapping):
        raise ValueError("the registered SBI_0.1C config lacks flow/training blocks")
    return {"flow": dict(flow), "training": dict(training)}


def build_endpoint_estimator_spec(
    base_spec: Mapping[str, Any], *, prior_config: Mapping[str, Any],
    condition_dim: int | None = None,
    condition_feature_names: Sequence[str] | None = None,
    condition_feature_units: Sequence[str] | None = None,
    condition_blocks: Sequence[Mapping[str, Any]] | None = None,
    condition_schema: str | None = None,
) -> dict[str, Any]:
    """Return the endpoint-width estimator spec that ``endpoint.pt`` was trained under.

    The flow width/depth and z-scoring come from ``base_spec`` through
    :func:`build_endpoint_network_spec`. Only the observation width changes; the
    11D sampling bounds are recorded so a loader can rebuild the same prior.
    """
    spec = build_endpoint_network_spec(
        base_spec,
        condition_dim=condition_dim,
        condition_feature_names=condition_feature_names,
        condition_feature_units=condition_feature_units,
        condition_blocks=condition_blocks,
        condition_schema=condition_schema,
    )
    spec["parameter_count"] = 11
    spec["sampling_bounds"] = validate_prior(prior_config).tolist()
    return spec


def build_endpoint_estimator(spec: Mapping[str, Any], *, device: str = "cpu"):
    """Rebuild the endpoint flow from its spec, then let the caller load the weights.

    The probe values are throwaway: the z-scoring buffers travel in the state
    dict and overwrite them on load. The result is a reconstruction template
    only; sample from a loaded, data-fitted estimator, never from the probe flow.
    """
    if not isinstance(spec, Mapping):
        raise TypeError("spec must be a mapping")
    observation_dim = spec.get("observation_dim")
    if isinstance(observation_dim, bool) or not isinstance(observation_dim, int):
        raise ValueError("the endpoint estimator requires an integer observation_dim")
    if int(observation_dim) < 200:
        raise ValueError("the endpoint estimator requires at least the registered 200D Q-V input")
    condition_dim = spec.get("condition_dim", int(observation_dim) - QV_OBSERVATION_DIM)
    if isinstance(condition_dim, bool) or not isinstance(condition_dim, int) or int(
        observation_dim
    ) != QV_OBSERVATION_DIM + int(condition_dim):
        raise ValueError("endpoint estimator observation_dim does not match condition_dim")
    if spec.get("condition_schema") == FULL_NATIVE_CONDITION_SCHEMA:
        names = tuple(spec.get("condition_feature_names", ()))
        units = tuple(spec.get("condition_feature_units", ()))
        scaler = spec.get("condition_scaler")
        if (
            int(condition_dim) != FULL_NATIVE_CONDITION_DIM
            or len(names) != FULL_NATIVE_CONDITION_DIM
            or len(units) != FULL_NATIVE_CONDITION_DIM
            or not isinstance(scaler, Mapping)
            or tuple(scaler.get("field_names", ())) != names
            or tuple(scaler.get("field_units", ())) != units
            or scaler.get("blocks") != spec.get("condition_blocks")
            or scaler.get("condition_dimension") != FULL_NATIVE_CONDITION_DIM
        ):
            raise ValueError("full-native estimator schema does not match its frozen condition scaler")
    elif spec.get("condition_schema") == PROJECTED_NATIVE_CONDITION_SCHEMA:
        names = tuple(spec.get("condition_feature_names", ()))
        units = tuple(spec.get("condition_feature_units", ()))
        projector = spec.get("condition_projector")
        if (
            int(condition_dim) < 1
            or int(condition_dim) > FULL_NATIVE_CONDITION_DIM
            or len(names) != int(condition_dim)
            or len(units) != int(condition_dim)
            or not isinstance(projector, Mapping)
            or projector.get("output_dim") != int(condition_dim)
            or tuple(projector.get("field_names", ())) != names
            or tuple(projector.get("field_units", ())) != units
            or projector.get("blocks") != spec.get("condition_blocks")
            or not isinstance(projector.get("scaler"), Mapping)
        ):
            raise ValueError("projected-native estimator schema does not match its frozen condition projector")
    import torch

    builder = build_endpoint_network_builder(spec)
    probe_theta = torch.zeros(2, 11, dtype=torch.float32)
    probe_x = torch.zeros(2, int(observation_dim), dtype=torch.float32)
    return builder(probe_theta, probe_x).to(device)


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _write_state_dict(path: Path, state_dict: Any) -> None:
    import torch

    temporary = path.with_name(f".{path.name}.pending")
    try:
        with temporary.open("wb") as handle:
            torch.save(state_dict, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _native_condition_identity(dataset: EndpointSbiDataset) -> dict[str, Any]:
    condition = dataset.native_condition
    return {
        name: condition.get(name)
        for name in ("cell_id", "rpt_cycle", "source_phase", "source_status", "source_member")
    }


def train_endpoint_posterior(
    dataset: EndpointSbiDataset,
    *,
    prior_config: Mapping[str, Any],
    base_spec: Mapping[str, Any],
    output_root: str | Path,
    epochs: int | None = None,
    device: str | None = None,
    seed: int | None = None,
    training: Mapping[str, Any] | None = None,
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train the endpoint -> 11D posterior and publish it atomically.

    ``base_spec`` is the registered flow block (``configs/sbi_0p1c_posterior.json``
    ``flow``); it is widened to the effective endpoint width, never mutated.
    ``training`` defaults to the
    registered SBI_0.1C ``training`` block. ``epochs`` overrides the recipe's
    ``max_num_epochs`` and ``device``/``seed`` override the caller-selected run
    values; all three are recorded. No authorization gate, hash binding or
    acceptance verdict is added.

    Returns the published training report. The artifact directory contains
    ``estimator.pt`` (state dict), ``estimator_spec.json`` (endpoint-width spec),
    ``training_report.json`` and ``manifest.json``.
    """
    if not isinstance(dataset, EndpointSbiDataset):
        raise TypeError("dataset must be an EndpointSbiDataset")
    if not isinstance(prior_config, Mapping):
        raise TypeError("prior_config must be a mapping")
    if not isinstance(base_spec, Mapping):
        raise TypeError("base_spec must be a mapping")
    output = validate_output_root(output_root)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    if training is None:
        registered = load_registered_training_recipe()
        recipe = _validate_training_recipe(registered["training"])
    else:
        recipe = _validate_training_recipe(training)
    planned_epochs = (
        recipe["max_num_epochs"] if epochs is None else _positive_int(epochs, "epochs")
    )
    resolved_device = str(recipe["device"] if device is None else device)
    if resolved_device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'")
    resolved_seed = (
        recipe["seed"] if seed is None else _nonnegative_int(seed, "seed")
    )

    inputs = build_endpoint_training_inputs(dataset, prior_config=prior_config)
    if not np.isfinite(inputs["x_train"]).all() or not np.isfinite(
        inputs["x_validation"]
    ).all():
        raise ValueError(
            "endpoint training input contains a non-finite value; the adapter "
            "drops only all-NaN condition columns and permits no fill, "
            "interpolation or borrowing"
        )

    condition_dim = int(inputs["condition_dim"])
    estimator_spec = build_endpoint_estimator_spec(
        base_spec, prior_config=prior_config, condition_dim=condition_dim
    )
    run = dict(recipe)
    run["max_num_epochs"] = planned_epochs
    run["seed"] = resolved_seed
    prior = build_prior(prior_config, resolved_device)

    network, losses, steps_per_epoch, batch_size = train_flow(
        estimator_spec,
        prior,
        inputs["theta_train"],
        inputs["x_train"],
        run,
        device=resolved_device,
        epochs=planned_epochs,
        on_epoch=on_epoch,
    )
    loss_values = [float(value) for value in losses]
    if not all(math.isfinite(value) for value in loss_values):
        raise ValueError("training produced a non-finite loss; no artifact was published")

    state_dict = network.state_dict() if hasattr(network, "state_dict") else network
    adapter_metadata = inputs["metadata"]
    report = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "dataset_role": "Joule-adapted",
        "scope": TRAINING_SCOPE,
        "status": TRAINING_STATUS,
        "created_utc": _utc(),
        "device": resolved_device,
        "seed": resolved_seed,
        "epochs": len(loss_values),
        "epochs_planned": planned_epochs,
        "epochs_overridden": epochs is not None
        and int(epochs) != int(recipe["max_num_epochs"]),
        "training_batch_size": int(batch_size),
        "configured_batch_size": int(run["training_batch_size"]),
        "learning_rate": float(run["learning_rate"]),
        "clip_max_norm": float(run["clip_max_norm"]),
        "steps_per_epoch": int(steps_per_epoch),
        "optimizer_steps": int(steps_per_epoch) * len(loss_values),
        "rows_per_epoch": int(steps_per_epoch) * int(batch_size),
        "training_example_count": int(inputs["theta_train"].shape[0]),
        "validation_example_count": int(inputs["theta_validation"].shape[0]),
        "train_loss_per_epoch": loss_values,
        "final_train_loss": loss_values[-1] if loss_values else None,
        "dataset_status": dataset.metadata.get("status"),
        "dataset_experiment": dataset.metadata.get("experiment"),
        "candidate_count": int(dataset.success_count),
        "train_count": int(dataset.train_count),
        "validation_count": int(dataset.validation_count),
        "train_ids": dataset.train_ids.tolist(),
        "validation_ids": dataset.validation_ids.tolist(),
        "native_condition_identity": _native_condition_identity(dataset),
        "input_assembly": adapter_metadata["input_assembly"],
        "input_dim": int(adapter_metadata["input_dim"]),
        "observation_dim": QV_OBSERVATION_DIM,
        "condition_dim": condition_dim,
        "condition_feature_names": list(adapter_metadata["condition_feature_names"]),
        "dropped_condition_features": list(adapter_metadata["dropped_condition_features"]),
        "condition_feature_nan_total": int(
            adapter_metadata["condition_feature_nan_total"]
        ),
        "measured_condition_qv_used_for_training": False,
        "measured_condition_qv_is_not_training_x": True,
        "parameter_truth_available": False,
        "posterior_generated": True,
        "scientific_acceptance": False,
        "verdict_emitted": False,
        "acceptance_threshold": None,
        "real_cells_used_for_training": False,
        "note": (
            "Endpoint-conditioned weights only. No parameter truth, model "
            "applicability or identifiability claim is made by this artifact."
        ),
    }
    manifest = {
        "schema_version": 1,
        "experiment": EXPERIMENT,
        "dataset_role": "Joule-adapted",
        "scope": TRAINING_SCOPE,
        "status": TRAINING_STATUS,
        "created_utc": report["created_utc"],
        "device": resolved_device,
        "seed": resolved_seed,
        "epochs": report["epochs"],
        "input_dim": report["input_dim"],
        "input_assembly": report["input_assembly"],
        "dataset_status": report["dataset_status"],
        "parameter_truth_available": False,
        "posterior_generated": True,
        "scientific_acceptance": False,
        "verdict_emitted": False,
        "artifacts": list(ARTIFACT_NAMES),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}_staging_", dir=output.parent) as staging:
        stage = Path(staging)
        _write_state_dict(stage / "estimator.pt", state_dict)
        _write_json(stage / "estimator_spec.json", estimator_spec)
        _write_json(stage / "training_report.json", report)
        _write_json(stage / "manifest.json", manifest)
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        stage.rename(output)
    return report


def _estimator_device(posterior: Any):
    import torch

    try:
        return next(posterior.posterior_estimator.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")


def _pairwise_log_density(log_density):
    if log_density.dim() != 2 or log_density.shape[0] != 1:
        raise ValueError(
            f"expected one log density per theta/x pair, got shape "
            f"{tuple(log_density.shape)}; sample dimensions are not part of this contract"
        )
    return log_density.reshape(-1)


class EndpointSbiPosterior:
    """Region-aware sampler for the endpoint-conditioned estimator.

    The condition is validated against the published estimator width before
    every call into the flow.
    The 11D sampling box is delegated to sbi; the joint physical region
    (``D_geom`` and ``D_OCV``) is applied here as a mask. Nothing is clipped.
    """

    def __init__(
        self,
        posterior: Any,
        prior_config: Mapping[str, Any],
        *,
        device: str | None = None,
        overdraw: float = 4.0,
        max_rounds: int = 64,
        observation_dim: int | None = None,
    ) -> None:
        import torch

        if observation_dim is None:
            observation_dim = ENDPOINT_OBSERVATION_DIM
        if (
            isinstance(observation_dim, bool)
            or not isinstance(observation_dim, int)
            or observation_dim < 200
        ):
            raise ValueError("the endpoint posterior requires at least the registered 200D Q-V input")
        if not isinstance(prior_config, Mapping):
            raise TypeError("prior_config must be a mapping")
        self._posterior = posterior
        self._config = prior_config
        self._overdraw = _positive_real(overdraw, "overdraw")
        self._max_rounds = _positive_int(max_rounds, "max_rounds")
        self._device = (
            torch.device(device) if device is not None else _estimator_device(posterior)
        )
        self.observation_dim = observation_dim
        self.region_applied = True
        self.leakage = None

    @property
    def device(self):
        return self._device

    @property
    def prior(self):
        return self._posterior.prior

    @property
    def posterior_estimator(self):
        return self._posterior.posterior_estimator

    def _reshape_x(self, x: Any):
        import torch

        if x is None:
            raise ValueError(
                "the endpoint posterior requires an explicit condition x; "
                "there is no default endpoint condition"
            )
        tensor = torch.as_tensor(x, dtype=torch.float32)
        if tensor.ndim == 1:
            if tensor.shape[0] != self.observation_dim:
                raise ValueError(
                    f"endpoint condition must have {self.observation_dim} features, "
                    f"got {tensor.shape[0]}"
                )
        elif tensor.ndim == 2:
            if tensor.shape[1] != self.observation_dim:
                raise ValueError(
                    f"endpoint condition must have {self.observation_dim} features, "
                    f"got {tensor.shape[1]}"
                )
        else:
            raise ValueError(
                f"endpoint condition must be ({self.observation_dim},) or "
                f"(batch, {self.observation_dim})"
            )
        return tensor.reshape(-1, self.observation_dim).to(self._device)

    def _mask(self, draws):
        import torch

        flat = draws.detach().cpu().numpy().reshape(-1, 11)
        mask = physical_domain_mask(flat, self._config).reshape(draws.shape[:-1])
        return torch.as_tensor(mask, device=draws.device)

    def _note_leakage(self, drawn: int, kept: int) -> None:
        fraction = 0.0 if drawn == 0 else 1.0 - kept / drawn
        self.leakage = fraction if self.leakage is None else max(self.leakage, fraction)

    def _draw_columns(
        self,
        total: int,
        x,
        *,
        reject_outside_prior: bool,
        max_sampling_time: float | None,
        show_progress_bars: bool,
    ):
        import torch

        request = max(1, int(np.ceil(total * self._overdraw)))
        pieces = []
        for start in range(0, x.shape[0], CONDITION_CHUNK):
            pieces.append(
                self._posterior.sample_batched(
                    (request,),
                    x[start : start + CONDITION_CHUNK],
                    reject_outside_prior=reject_outside_prior,
                    max_sampling_time=max_sampling_time,
                    return_partial_on_timeout=False,
                    show_progress_bars=show_progress_bars,
                )
            )
        return torch.cat(pieces, dim=1)

    def sample_batched(
        self,
        sample_shape,
        x,
        *,
        reject_outside_prior: bool = True,
        max_sampling_time: float | None = DEFAULT_MAX_SAMPLING_TIME,
        show_progress_bars: bool = False,
    ):
        """Draw ``sample_shape`` region-valid samples per endpoint condition row."""
        import torch

        shape = tuple(sample_shape)
        if len(shape) != 1:
            raise ValueError("sample_batched expects a single sample dimension")
        total = int(shape[0])
        if total < 1:
            raise ValueError("sample_shape must be positive")
        x = self._reshape_x(x)
        columns = x.shape[0]
        if columns < 1:
            raise ValueError("at least one endpoint condition row is required")
        pools: list[list[Any]] = [[] for _ in range(columns)]
        drawn = kept = 0
        for _ in range(self._max_rounds):
            if all(sum(piece.shape[0] for piece in pool) >= total for pool in pools):
                break
            draws = self._draw_columns(
                total,
                x,
                reject_outside_prior=reject_outside_prior,
                max_sampling_time=max_sampling_time,
                show_progress_bars=show_progress_bars,
            )
            valid = self._mask(draws)
            drawn += int(valid.numel())
            kept += int(valid.sum())
            for column in range(columns):
                accepted = draws[valid[:, column], column]
                if accepted.shape[0]:
                    pools[column].append(accepted)
        counts = [int(sum(piece.shape[0] for piece in pool)) for pool in pools]
        if min(counts) < total:
            self._note_leakage(drawn, kept)
            raise RuntimeError(
                f"could not draw {total} region-valid samples per observation after "
                f"{self._max_rounds} rounds; in-region fraction "
                f"{kept / max(drawn, 1):.4f}"
            )
        self._note_leakage(drawn, kept)
        return torch.stack([torch.cat(pool)[:total] for pool in pools], dim=1)

    def sample(
        self,
        sample_shape=(),
        x=None,
        *,
        reject_outside_prior: bool = True,
        max_sampling_time: float | None = DEFAULT_MAX_SAMPLING_TIME,
        show_progress_bars: bool = False,
    ):
        """Draw ``sample_shape`` samples for one explicit endpoint condition; no P2D."""
        if x is None:
            raise ValueError(
                "the endpoint posterior requires an explicit condition x; "
                "there is no default endpoint condition"
            )
        shape = tuple(sample_shape) if not isinstance(sample_shape, int) else (sample_shape,)
        single = len(shape) == 0
        total = 1 if single else int(np.prod(shape))
        observations = self._reshape_x(x)
        if observations.shape[0] != 1:
            raise ValueError("sample expects exactly one condition row; use sample_batched")
        draws = self.sample_batched(
            (total,),
            observations,
            reject_outside_prior=reject_outside_prior,
            max_sampling_time=max_sampling_time,
            show_progress_bars=show_progress_bars,
        )[:, 0]
        return draws[0] if single else draws.reshape(shape + (11,))

    def estimator_log_prob(self, theta, x):
        """Raw per-pair conditional density, one value per pair, no region masking."""
        import torch

        theta_tensor = torch.as_tensor(theta, dtype=torch.float32).reshape(-1, 11).to(
            self._device
        )
        x_tensor = self._reshape_x(x)
        if x_tensor.shape[0] != theta_tensor.shape[0]:
            raise ValueError("theta and x must describe the same number of pairs")
        return _pairwise_log_density(
            self._posterior.posterior_estimator.log_prob(theta_tensor, x_tensor)
        )

    def log_prob(self, theta, x=None, *, norm_posterior: bool = False):
        """Region-masked log density, one value per pair. Outside the region: -inf."""
        import torch

        theta_tensor = torch.as_tensor(theta, dtype=torch.float32).reshape(-1, 11)
        values = theta_tensor.detach().cpu().numpy()
        inside = torch.as_tensor(
            physical_domain_mask(values, self._config), device=self._device
        )
        x_tensor = self._reshape_x(x)
        if x_tensor.shape[0] != theta_tensor.shape[0]:
            raise ValueError("theta and x must describe the same number of pairs")
        flat = _pairwise_log_density(
            self._posterior.posterior_estimator.log_prob(
                theta_tensor.to(self._device), x_tensor
            )
        )
        return torch.where(inside, flat, torch.full_like(flat, float("-inf")))

    @classmethod
    def load(
        cls,
        directory: str | Path,
        prior_config: Mapping[str, Any],
        *,
        device: str = "cpu",
        model_path: str | Path | None = None,
        **kwargs: Any,
    ) -> "EndpointSbiPosterior":
        """Rebuild and load one published endpoint estimator."""
        import torch
        from sbi.inference.posteriors.direct_posterior import DirectPosterior

        directory = Path(directory)
        spec = json.loads((directory / "estimator_spec.json").read_text(encoding="utf-8"))
        observation_dim = spec.get("observation_dim")
        if (
            isinstance(observation_dim, bool)
            or not isinstance(observation_dim, int)
            or observation_dim < 200
        ):
            raise ValueError("published estimator spec has an invalid observation_dim")
        estimator = build_endpoint_estimator(spec, device=device)
        state_file = (
            Path(model_path) if model_path is not None else directory / "estimator.pt"
        )
        if not state_file.is_file():
            raise FileNotFoundError(f"missing endpoint estimator state: {state_file}")
        estimator.load_state_dict(
            torch.load(state_file, map_location=device, weights_only=True)
        )
        estimator.eval()
        return cls(
            DirectPosterior(
                posterior_estimator=estimator,
                prior=build_prior(prior_config, device),
            ),
            prior_config,
            device=device,
            observation_dim=observation_dim,
            **kwargs,
        )
