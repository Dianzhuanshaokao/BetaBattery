from types import SimpleNamespace

import numpy as np
import pytest

import calibration.mj1_pretrained_model as backend


def test_bad_checksum_is_rejected_before_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    path.write_bytes(b"untrusted bytes")
    calls = []
    monkeypatch.setattr(backend, "_load_native", lambda path: calls.append(path))
    with pytest.raises(ValueError, match="SHA256"):
        backend.inspect_model(path)
    assert calls == []


def test_describe_training_object_does_not_build_or_sample_posterior():
    def forbidden(*a, **kw):
        raise AssertionError("must not train/build/sample")

    obj = SimpleNamespace(
        _prior=SimpleNamespace(
            base_dist=SimpleNamespace(low=np.zeros(11), high=np.ones(11))
        ),
        _x_shape=(1, 100),
        _theta_roundwise=[SimpleNamespace(shape=(50000, 11))],
        _x_roundwise=[SimpleNamespace(shape=(50000, 100))],
        _posterior=None,
        _model_bank=[],
        _neural_net=object(),
        train=forbidden,
        build_posterior=forbidden,
    )
    info = backend.describe_model(obj)
    assert info["parameter_dimension"] == 11
    assert info["condition_shape"] == [1, 100]
    assert info["saved_posterior_present"] is False
    assert info["sampling_performed"] is False
