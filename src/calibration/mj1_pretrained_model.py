"""Checksum-pinned, native read-only model inspection; no posterior construction."""

import hashlib
import io
import pickle
import sys

import numpy as np

MODEL_SHA256 = "ded99f1454d14cca03414cf840b4e198915d74aa7d490a6b3b9dfa1522b68c54"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_native(path):
    if sys.version_info[:2] != (3, 9):
        raise RuntimeError(
            "model inspection requires the isolated Python 3.9 / sbi 0.22.0 environment"
        )
    import importlib.metadata

    if importlib.metadata.version("sbi") != "0.22.0":
        raise RuntimeError("expected sbi==0.22.0")
    import torch

    class CPUUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch.storage" and name == "_load_from_bytes":
                return lambda raw: torch.load(io.BytesIO(raw), map_location="cpu")
            return super().find_class(module, name)

    with path.open("rb") as stream:
        model = CPUUnpickler(stream).load()
    model._device = "cpu"
    model._neural_net = model._neural_net.to("cpu").eval()
    return model


def describe_model(model):
    def array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, float)

    prior = model._prior.base_dist
    lo = array(prior.low)
    hi = array(prior.high)
    shape = list(model._x_shape)
    if (
        lo.shape != (11,)
        or hi.shape != (11,)
        or not np.isfinite(lo).all()
        or not np.isfinite(hi).all()
        or np.any(lo >= hi)
    ):
        raise ValueError("unexpected model prior structure")
    if shape != [1, 100]:
        raise ValueError("unexpected model conditioning shape")
    return dict(
        runtime_class=type(model).__module__ + "." + type(model).__name__,
        neural_net_class=type(model._neural_net).__name__,
        parameter_dimension=11,
        condition_shape=shape,
        training_parameter_shapes=[list(x.shape) for x in model._theta_roundwise],
        training_observation_shapes=[list(x.shape) for x in model._x_roundwise],
        prior_low=lo.tolist(),
        prior_high=hi.tolist(),
        saved_posterior_present=model._posterior is not None,
        saved_model_bank_count=len(model._model_bank),
        training_performed=False,
        sampling_performed=False,
    )


def inspect_model(path):
    before = _sha256(path)
    if before != MODEL_SHA256:
        raise ValueError("model SHA256 is not the approved pretrained artifact")
    model = _load_native(path)
    report = describe_model(model)
    if _sha256(path) != before:
        raise ValueError("model file changed during inspection")
    return dict(model_sha256=before, model_file_unchanged=True, **report)
