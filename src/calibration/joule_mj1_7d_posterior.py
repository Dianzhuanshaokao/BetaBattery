"""Thin, explicitly gated wrapper for an already-built 7D conditional posterior.

This module does not build a prior, train a network, load weights, or sample during
construction. It accepts raw 488D difference observations, applies the registered
shared-base Cholesky transform, and forwards the resulting float32 condition to the
caller-provided sbi posterior. The posterior event remains the seven registered
log10 coordinates; physical-unit decoding belongs to the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path

from project_paths import resolve_config_path
import shutil
import tempfile

import numpy as np
import torch


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/joule_mj1_7d_posterior.json"
_SCENARIOS = frozenset({"low", "base", "high"})
_PARAMETER_DIMENSION = 7
_OBSERVATION_DIMENSION = 488
_ARTIFACT_SCHEMA_VERSION = 1
_ARTIFACT_FILES = frozenset({
    "README.md",
    "estimator_state.pt",
    "base_cholesky.npy",
    "construction_theta.npy",
    "construction_x.npy",
    "training_config.json",
    "prior_config.json",
    "observation_contract.json",
    "dataset_manifest.json",
})
_PRIOR_CONFIG = "configs/mj1_li2025_7d_informative_prior.json"
_OBSERVATION_CONFIG = "configs/joule_mj1_7d_observation.json"
_SOURCE_OBSERVATION = "data/LG_MJ1/observations/cell_1_ageing_observations.json"
_PROJECT_ROOT = _CONFIG_PATH.parents[1]
_CHOLESKY_ATOL = 1e-12


def _cholesky_matches(factor, registered) -> bool:
    """Compare a stored Cholesky factor with the registered factor.

    ``np.linalg.cholesky`` is deterministic on one machine but can differ by one
    ULP across CPU/BLAS configurations. Exact equality would make an artifact
    unloadable on another node, so the comparison uses the registered raw-data
    absolute tolerance instead.
    """
    factor = np.asarray(factor)
    if factor.shape != np.asarray(registered).shape:
        return False
    return bool(np.allclose(factor, registered, rtol=0.0, atol=_CHOLESKY_ATOL))
_ARTIFACT_README = """# Joule MJ1 7D posterior weights

This directory holds one scenario's conditional NSF tensor state and the provenance
needed to rebuild it. `metadata.json` records the scenario, authorization, registered
contracts, dataset-manifest digest, and per-file SHA-256 values. `estimator_state.pt`
contains a tensor-only state dict; the `.npy` files contain the shared base factor and
two bounded training rows used only to reconstruct the architecture. Full fitted theta
standardization is restored from the estimator state dict. The JSON files retain the
training, prior, observation, and dataset-manifest snapshots.

Maintain this directory as an immutable artifact: publish through
`save_seven_d_posterior`, verify through `load_seven_d_posterior`, and do not edit files
in place. It contains no pickled inference object and loading never samples or evaluates
the posterior.
"""


def _execution_policy(config: Mapping | None) -> tuple[bool, str | None]:
    """Read only the posterior execution gate; all other training policy is external."""
    if config is None:
        payload = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    elif isinstance(config, Mapping):
        payload = config
    else:
        raise ValueError("config must be a mapping")
    if not isinstance(payload, Mapping):
        raise ValueError("posterior config must be a mapping")

    authorized = payload.get("posterior_execution_authorized")
    if type(authorized) is not bool:
        raise ValueError("posterior_execution_authorized must be an explicit boolean")
    authorization = payload.get("posterior_execution_authorization")
    if authorization is not None and (
        not isinstance(authorization, str) or not authorization.strip()
    ):
        raise ValueError("posterior_execution_authorization must be a non-empty name or null")
    if authorized and authorization is None:
        raise ValueError(
            "authorized posterior execution requires a named authorization"
        )
    return authorized, authorization


def _posterior_device(posterior) -> torch.device:
    """Use the already-built estimator's device, falling back to its declared device."""
    estimator = getattr(posterior, "posterior_estimator", None)
    try:
        return next(estimator.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        declared = getattr(posterior, "device", None)
        return torch.device("cpu" if declared is None else declared)


class JouleMj1SevenDPosterior:
    """Single-scenario adapter around a caller-built sbi posterior.

    Each instance is tied to exactly one of low, base or high. It reuses the caller's
    base-scenario Cholesky array for every condition and never pools scenarios.
    Sample and log_prob are blocked by the registered execution gate unless it contains
    both an explicit true flag and a non-empty authorization name. Supplying a test
    contract is intended only for fake-posterior tests.
    """

    def __init__(
        self,
        posterior,
        *,
        scenario: str,
        base_cholesky: np.ndarray,
        config: Mapping | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        if not callable(getattr(posterior, "sample", None)) or not callable(
            getattr(posterior, "log_prob", None)
        ):
            raise TypeError("posterior must provide sample and log_prob methods")
        if not isinstance(scenario, str) or scenario not in _SCENARIOS:
            raise ValueError("scenario must be one of low, base, or high")
        posterior_scenario = getattr(posterior, "scenario", None)
        if posterior_scenario is not None and posterior_scenario != scenario:
            raise ValueError("posterior scenario does not match this inference object")
        if base_cholesky is None:
            raise ValueError("the shared base-scenario Cholesky factor must be supplied")

        factor = np.asarray(base_cholesky, dtype=np.float64)
        if (
            factor.shape != (_OBSERVATION_DIMENSION, _OBSERVATION_DIMENSION)
            or not np.isfinite(factor).all()
            or np.any(np.triu(factor, k=1) != 0.0)
            or np.any(np.diag(factor) <= 0.0)
        ):
            raise ValueError(
                "base_cholesky must be a finite lower-triangular 488x488 factor"
            )

        self._posterior = posterior
        self._scenario = scenario
        # np.asarray keeps the same object for the registered float64 cache; do not
        # copy or rebuild the factor for each scenario or observation.
        self._base_cholesky = factor
        (
            self._posterior_execution_authorized,
            self._posterior_execution_authorization,
        ) = _execution_policy(config)
        self._device = torch.device(device) if device is not None else _posterior_device(posterior)

    @property
    def scenario(self) -> str:
        """The fixed discrepancy scenario for this inference object."""
        return self._scenario

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def base_cholesky(self) -> np.ndarray:
        """The shared base factor supplied by the caller."""
        return self._base_cholesky

    @property
    def parameter_coordinates(self) -> str:
        """The posterior event is the registered seven-dimensional log10 vector."""
        return "log10"

    @property
    def posterior_execution_authorized(self) -> bool:
        return self._posterior_execution_authorized

    @property
    def posterior_execution_authorization(self) -> str | None:
        return self._posterior_execution_authorization

    def _require_execution_authorized(self) -> None:
        if (
            not self._posterior_execution_authorized
            or not self._posterior_execution_authorization
        ):
            raise PermissionError(
                "posterior execution requires posterior_execution_authorized=true "
                "and a non-empty named posterior_execution_authorization"
            )

    @staticmethod
    def _validate_forward_kwargs(kwargs: Mapping) -> None:
        if "x" in kwargs or "scenario" in kwargs:
            raise ValueError(
                "condition x and scenario are fixed by this wrapper; pass raw_observation"
            )

    def _condition(self, raw_observation) -> torch.Tensor:
        values = np.asanyarray(raw_observation)
        if values.shape not in (
            (_OBSERVATION_DIMENSION,),
            (1, _OBSERVATION_DIMENSION),
        ):
            raise ValueError(
                "one raw 488D difference observation is required per posterior call"
            )

        from calibration.joule_mj1_7d_training import whiten_difference_observation

        whitened = whiten_difference_observation(
            values, base_cholesky=self._base_cholesky
        )
        whitened = np.asarray(whitened)
        if whitened.shape == (_OBSERVATION_DIMENSION,):
            whitened = whitened[np.newaxis, :]
        if (
            whitened.shape != (1, _OBSERVATION_DIMENSION)
            or whitened.dtype != np.dtype(np.float32)
            or not np.isfinite(whitened).all()
        ):
            raise ValueError(
                "whitening must return one finite float32 condition with shape (1, 488)"
            )
        return torch.as_tensor(whitened, dtype=torch.float32, device=self._device)

    def sample(self, sample_shape=torch.Size(), *, raw_observation, **kwargs):
        """Forward one condition to sbi without squeezing or decoding the log10 event."""
        self._require_execution_authorized()
        self._validate_forward_kwargs(kwargs)
        condition = self._condition(raw_observation)
        samples = self._posterior.sample(
            sample_shape=sample_shape, x=condition, **kwargs
        )
        sample_shape_out = tuple(getattr(samples, "shape", ()))
        if not sample_shape_out or sample_shape_out[-1] != _PARAMETER_DIMENSION:
            raise ValueError("posterior samples must retain the seven-dimensional log10 event")
        return samples

    def log_prob(self, theta, *, raw_observation, **kwargs):
        """Forward log10 parameter rows and one shared condition to sbi."""
        self._require_execution_authorized()
        self._validate_forward_kwargs(kwargs)
        parameters = torch.as_tensor(theta, dtype=torch.float32, device=self._device)
        if parameters.ndim == 1:
            parameters = parameters.unsqueeze(0)
        if (
            parameters.ndim != 2
            or parameters.shape[-1] != _PARAMETER_DIMENSION
            or parameters.shape[0] < 1
        ):
            raise ValueError("theta must have shape (7,) or (N, 7) in log10 coordinates")

        condition = self._condition(raw_observation)
        # DirectPosterior.log_prob broadcasts its one-row condition over theta rows.
        # Preserve that supported single-observation shape; do not expand x to N rows.
        log_prob = self._posterior.log_prob(parameters, x=condition, **kwargs)
        if tuple(getattr(log_prob, "shape", ())) != (parameters.shape[0],):
            raise ValueError("posterior log_prob must return one value per parameter row")
        return log_prob


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(config: Mapping | None) -> tuple[dict, bytes]:
    if config is None:
        raw = _CONFIG_PATH.read_bytes()
        payload = json.loads(raw)
    elif isinstance(config, Mapping):
        payload = dict(config)
        raw = _json_bytes(payload)
    else:
        raise ValueError("config must be a mapping")
    if not isinstance(payload, dict):
        raise ValueError("training config must be a JSON object")
    return payload, raw


def _registered_provenance(payload: Mapping) -> tuple[bytes, bytes, str, str, str]:
    if payload.get("prior_config") != _PRIOR_CONFIG or payload.get("observation_contract") != _OBSERVATION_CONFIG:
        raise ValueError("7D artifact must use the registered prior and observation contracts")
    prior_path = resolve_config_path(_PROJECT_ROOT / _PRIOR_CONFIG)
    observation_path = resolve_config_path(_PROJECT_ROOT / _OBSERVATION_CONFIG)
    prior_bytes = prior_path.read_bytes()
    observation_bytes = observation_path.read_bytes()
    prior_digest = _sha256_bytes(prior_bytes)
    observation_digest = _sha256_bytes(observation_bytes)
    if payload.get("prior_config_sha256") != prior_digest:
        raise ValueError("registered 7D prior configuration hash differs")
    if payload.get("observation_contract_sha256") != observation_digest:
        raise ValueError("registered 7D observation contract hash differs")
    observation_payload = json.loads(observation_bytes)
    if observation_payload.get("source_observation_snapshot") != _SOURCE_OBSERVATION:
        raise ValueError("registered observation contract names an unexpected source snapshot")
    source_digest = _sha256_file(_PROJECT_ROOT / _SOURCE_OBSERVATION)
    if observation_payload.get("source_observation_snapshot_sha256") != source_digest:
        raise ValueError("registered Joule source-observation snapshot hash differs")
    return prior_bytes, observation_bytes, prior_digest, observation_digest, source_digest


def _validate_training_authorization(payload: Mapping, trainer_metadata: Mapping) -> str:
    execution = payload.get("training_execution")
    if not isinstance(execution, Mapping) or execution.get("approved") is not True:
        raise PermissionError("posterior artifact save requires approved training_execution")
    authorization = execution.get("authorization")
    if not isinstance(authorization, str) or not authorization.strip():
        raise PermissionError("posterior artifact save requires a named training authorization")
    if execution.get("budget_consumed") is not False:
        raise PermissionError("posterior artifact save requires an unconsumed training authorization")
    if not isinstance(trainer_metadata, Mapping):
        raise ValueError("trainer_metadata must be a mapping from the approved trainer")
    if trainer_metadata.get("training_authorization") != authorization:
        raise ValueError("trainer metadata must carry the matching training authorization")
    if not isinstance(trainer_metadata.get("method_authorization"), str) or not trainer_metadata[
        "method_authorization"
    ].strip():
        raise ValueError("trainer metadata must carry its method authorization")
    for name in ("epochs", "optimizer_steps"):
        value = trainer_metadata.get(name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"trainer metadata must record positive {name}")
    return authorization


def _training_tensors(construction_theta, construction_x) -> tuple[np.ndarray, np.ndarray]:
    theta_source = torch.as_tensor(construction_theta)
    x_source = torch.as_tensor(construction_x)
    if theta_source.ndim != 2 or theta_source.shape[1] != _PARAMETER_DIMENSION or theta_source.shape[0] < 2:
        raise ValueError("construction_theta must have shape (N>=2, 7)")
    if x_source.shape != (theta_source.shape[0], _OBSERVATION_DIMENSION):
        raise ValueError("construction_x must have shape (N, 488) matching construction_theta")
    # Only two real training rows are needed to instantiate the declared builder.
    # The full fitted theta normalization is carried by the estimator's state buffers.
    theta = theta_source[:2].to(dtype=torch.float32).detach().cpu().numpy().copy()
    condition = x_source[:2].to(dtype=torch.float32).detach().cpu().numpy().copy()
    if not np.isfinite(theta).all() or not np.isfinite(condition).all():
        raise ValueError("construction tensors must be finite")
    return theta, condition


def _estimator_state(estimator) -> dict[str, torch.Tensor]:
    if not isinstance(estimator, torch.nn.Module):
        raise TypeError("estimator must be the trained conditional nn.Module")
    state = estimator.state_dict()
    if not isinstance(state, Mapping) or not state:
        raise ValueError("estimator state_dict must be a non-empty mapping")
    result = {}
    for name, value in state.items():
        if not isinstance(name, str) or not isinstance(value, torch.Tensor):
            raise TypeError("estimator state_dict must contain only named tensors")
        result[name] = value.detach().cpu().contiguous().clone()
    return result


def _write_bytes(path: Path, content: bytes) -> None:
    with path.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _write_npy(path: Path, array: np.ndarray) -> None:
    with path.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def save_seven_d_posterior(
    output_dir,
    *,
    estimator,
    scenario: str,
    base_cholesky,
    construction_theta,
    construction_x,
    dataset_manifest: Mapping,
    trainer_metadata: Mapping,
    config: Mapping | None = None,
) -> dict:
    """Stage and publish one approved scenario's conditional NSF weights and provenance.

    Only the tensor state dict is serialized. The training-only construction rows are
    retained so loading can rebuild the registered network with its fitted theta
    standardization before applying the strict state dict. This function never trains,
    samples, evaluates a posterior, or consumes/mutates the authorization config.
    """
    if not isinstance(scenario, str) or scenario not in _SCENARIOS:
        raise ValueError("scenario must be one of low, base, or high")
    payload, training_config_bytes = _load_config(config)
    authorization = _validate_training_authorization(payload, trainer_metadata)
    if not isinstance(dataset_manifest, Mapping):
        raise ValueError("dataset_manifest must be the parsed frozen dataset manifest")
    dataset_bytes = _json_bytes(dict(dataset_manifest))
    trainer_bytes = _json_bytes(dict(trainer_metadata))

    from calibration.joule_mj1_7d_training import (
        build_network_builder,
        build_working_error_model,
        resolve_trained_network_recipe,
    )

    build_network_builder(payload)
    effective_recipe = resolve_trained_network_recipe(payload, trainer_metadata=trainer_metadata)
    prior_bytes, observation_bytes, prior_digest, observation_digest, source_digest = _registered_provenance(
        payload
    )
    registered_factor = build_working_error_model("base", config=payload).cholesky
    factor = np.asarray(base_cholesky, dtype=np.float64)
    if not _cholesky_matches(factor, registered_factor):
        raise ValueError("base_cholesky must match the registered base-scenario factor")
    theta_array, x_array = _training_tensors(construction_theta, construction_x)
    state = _estimator_state(estimator)

    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite posterior artifact: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging_", dir=target.parent))
    try:
        _write_bytes(stage / "training_config.json", training_config_bytes)
        _write_bytes(stage / "prior_config.json", prior_bytes)
        _write_bytes(stage / "observation_contract.json", observation_bytes)
        _write_bytes(stage / "dataset_manifest.json", dataset_bytes)
        _write_bytes(stage / "README.md", _ARTIFACT_README.encode("utf-8"))
        _write_npy(stage / "base_cholesky.npy", factor)
        _write_npy(stage / "construction_theta.npy", theta_array)
        _write_npy(stage / "construction_x.npy", x_array)
        with (stage / "estimator_state.pt").open("wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())

        metadata = {
            "schema_version": _ARTIFACT_SCHEMA_VERSION,
            "artifact_type": "joule_mj1_7d_conditional_posterior_weights",
            "scenario": scenario,
            "parameter_coordinates": "log10",
            "training_authorization": authorization,
            "training_config_sha256": _sha256_bytes(training_config_bytes),
            "prior_config_sha256": prior_digest,
            "observation_contract_sha256": observation_digest,
            "source_observation_snapshot_sha256": source_digest,
            "dataset_manifest_sha256": _sha256_bytes(dataset_bytes),
            "network_recipe": payload["network_recipe"],
            "effective_network_recipe": effective_recipe,
            "construction": {
                "theta_shape": list(theta_array.shape),
                "x_shape": list(x_array.shape),
                "dtype": "float32",
            },
            "trainer_metadata": json.loads(trainer_bytes),
            "files_sha256": {name: _sha256_file(stage / name) for name in sorted(_ARTIFACT_FILES)},
        }
        _write_bytes(stage / "metadata.json", _json_bytes(metadata))
        if target.exists():
            raise FileExistsError(f"refusing to overwrite posterior artifact: {target}")
        stage.rename(target)
        _sync_directory(target.parent)
        return metadata
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def _read_json_file(path: Path) -> dict:
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"artifact JSON must contain an object: {path.name}")
    return value


def _verify_artifact_files(directory: Path, metadata: Mapping) -> None:
    recorded = metadata.get("files_sha256")
    if not isinstance(recorded, Mapping) or set(recorded) != _ARTIFACT_FILES:
        raise ValueError("posterior artifact file manifest differs from the registered layout")
    for name, expected in recorded.items():
        path = directory / name
        if not path.is_file() or not isinstance(expected, str) or _sha256_file(path) != expected:
            raise ValueError(f"posterior artifact file is missing or changed: {name}")


def load_seven_d_posterior(
    output_dir,
    *,
    config: Mapping | None = None,
    device: str | torch.device = "cpu",
    prior_generator: torch.Generator | None = None,
) -> JouleMj1SevenDPosterior:
    """Rebuild the trained NSF, strictly load its weights, and return the gated wrapper.

    When the saved training config sets ``use_capacity_schedule``, the builder follows
    ``scheduled_network_recipe`` for the distinct training-candidate count recorded in
    that config and in ``trainer_metadata``. A 32-candidate artifact therefore reloads
    the 32/3/32 weights even though the stored top-level ``network_recipe`` stays
    128/5/128. Loading uses no sample or log-probability call. The current ``config``
    is passed only to the wrapper's posterior-execution gate; saved training approval
    never authorizes inference by itself.
    """
    directory = Path(output_dir)
    metadata = _read_json_file(directory / "metadata.json")
    if (
        metadata.get("schema_version") != _ARTIFACT_SCHEMA_VERSION
        or metadata.get("artifact_type") != "joule_mj1_7d_conditional_posterior_weights"
        or metadata.get("parameter_coordinates") != "log10"
        or metadata.get("scenario") not in _SCENARIOS
    ):
        raise ValueError("unsupported or malformed 7D posterior artifact")
    _verify_artifact_files(directory, metadata)

    saved_config_bytes = (directory / "training_config.json").read_bytes()
    saved_config = _read_json_file(directory / "training_config.json")
    if _sha256_bytes(saved_config_bytes) != metadata.get("training_config_sha256"):
        raise ValueError("posterior artifact training config changed")
    runtime_config, _ = _load_config(config)
    identity_keys = (
        "prior_config",
        "prior_config_sha256",
        "observation_contract",
        "observation_contract_sha256",
        "conditioning",
        "representation",
        "dimension",
        "working_error",
        "network_recipe",
        "r_observation_operator",
        "trainer_method",
        "dataset_policy",
        "training_hyperparameters",
    )
    if any(runtime_config.get(name) != saved_config.get(name) for name in identity_keys):
        raise ValueError("posterior config differs from the artifact's registered inference identity")
    _, _, _, _, source_digest = _registered_provenance(runtime_config)
    if runtime_config.get("network_recipe") != saved_config.get("network_recipe"):
        raise ValueError("posterior artifact network recipe differs from the active config")

    _, _, prior_digest, observation_digest, saved_source_digest = _registered_provenance(saved_config)
    if (
        _sha256_bytes((directory / "prior_config.json").read_bytes()) != prior_digest
        or _sha256_bytes((directory / "observation_contract.json").read_bytes()) != observation_digest
        or metadata.get("prior_config_sha256") != prior_digest
        or metadata.get("observation_contract_sha256") != observation_digest
        or metadata.get("source_observation_snapshot_sha256") != saved_source_digest
        or saved_source_digest != source_digest
    ):
        raise ValueError("posterior artifact prior or observation provenance changed")
    if _sha256_bytes((directory / "dataset_manifest.json").read_bytes()) != metadata.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("posterior artifact dataset manifest changed")

    from calibration.joule_mj1_7d_training import (
        build_trained_network_builder,
        build_working_error_model,
        resolve_trained_network_recipe,
    )

    registered_factor = build_working_error_model("base", config=runtime_config).cholesky
    factor = np.load(directory / "base_cholesky.npy", allow_pickle=False)
    if factor.dtype != np.dtype(np.float64) or not _cholesky_matches(factor, registered_factor):
        raise ValueError("posterior artifact base factor differs from the registered base scenario")
    theta = np.load(directory / "construction_theta.npy", allow_pickle=False)
    condition = np.load(directory / "construction_x.npy", allow_pickle=False)
    theta, condition = _training_tensors(theta, condition)
    construction = metadata.get("construction")
    if not isinstance(construction, Mapping) or construction.get("theta_shape") != list(theta.shape) or construction.get(
        "x_shape"
    ) != list(condition.shape):
        raise ValueError("posterior artifact construction tensor metadata differs")

    requested_device = torch.device(device)
    trainer_metadata = metadata.get("trainer_metadata")
    if trainer_metadata is not None and not isinstance(trainer_metadata, Mapping):
        raise ValueError("posterior artifact trainer metadata must be a mapping")
    effective_recipe = resolve_trained_network_recipe(
        saved_config,
        trainer_metadata=trainer_metadata if isinstance(trainer_metadata, Mapping) else None,
    )
    recorded_effective = metadata.get("effective_network_recipe")
    if recorded_effective is not None and recorded_effective != effective_recipe:
        raise ValueError(
            "posterior artifact effective network recipe differs from the saved config"
        )
    builder = build_trained_network_builder(
        saved_config,
        trainer_metadata=trainer_metadata if isinstance(trainer_metadata, Mapping) else None,
    )
    estimator = builder(torch.from_numpy(theta), torch.from_numpy(condition)).to(requested_device)
    try:
        resolved_device = next(estimator.parameters()).device
    except StopIteration:
        resolved_device = requested_device
    state = torch.load(directory / "estimator_state.pt", map_location=resolved_device, weights_only=True)
    if not isinstance(state, Mapping) or not state or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in state.items()
    ):
        raise ValueError("posterior artifact estimator state must contain only named tensors")
    estimator.load_state_dict(state, strict=True)
    estimator.eval()

    from sbi.inference.posteriors.direct_posterior import DirectPosterior
    from calibration.joule_mj1_7d_prior import JouleMj1SevenDPrior

    if prior_generator is None:
        prior_generator = torch.Generator(device=resolved_device)
    if not isinstance(prior_generator, torch.Generator) or torch.device(prior_generator.device) != resolved_device:
        raise ValueError("prior_generator must be a torch.Generator on the requested device")
    prior = JouleMj1SevenDPrior(generator=prior_generator)
    posterior = DirectPosterior(posterior_estimator=estimator, prior=prior)
    return JouleMj1SevenDPosterior(
        posterior,
        scenario=metadata["scenario"],
        base_cholesky=factor,
        config=config,
        device=resolved_device,
    )
