"""Bounded native DirectPosterior validation, separate from formal publication."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from calibration.mj1_identification import _observation


class CandidateBudgetExceeded(RuntimeError):
    pass


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def one_c_observation(curve, record):
    from scipy.interpolate import interp1d

    _, info = _observation(curve, record)
    if abs(info["c_rate"] - 1.0) > 0.05:
        raise ValueError("only 1C is authorized for this validation")
    t = curve.time_s.to_numpy(dtype=float)
    if not np.all(np.diff(t) > 0):
        raise ValueError("time must be strictly increasing")
    t = t - t[0]
    grid = np.linspace(0.0, t[-1], 100)
    voltage = interp1d(t, curve.voltage_v.to_numpy(dtype=float), kind="slinear")(grid)
    obs = np.sqrt((grid / 3600.0) ** 2 + ((voltage - 2.5) / 1.7) ** 2)
    info.update(
        normalization_current_a=3.5,
        time_normalization="t/3600",
        interpolator="slinear",
        experimental_noise_added=False,
    )
    return obs.astype(np.float32).reshape(1, 100), info


@contextmanager
def count_proposals(flow, support, publish, limit=100000):
    """Observe native proposals without changing draws or the acceptance test."""
    original = flow.sample
    had_instance_method = "sample" in vars(flow)
    instance_method = vars(flow).get("sample")
    counter = dict(candidates=0, in_support=0, nonfinite_candidates=0)

    def counted(n, *args, **kwargs):
        if counter["candidates"] + n > limit:
            raise CandidateBudgetExceeded(
                "next native batch would exceed candidate budget"
            )
        values = original(n, *args, **kwargs)
        flat = values.reshape(n, -1)
        array = flat.detach().cpu().numpy() if hasattr(flat, "detach") else flat
        counter["candidates"] += n
        counter["nonfinite_candidates"] += int((~np.isfinite(array).all(axis=1)).sum())
        if not np.isfinite(array).all():
            publish(dict(counter))
            raise ValueError("nonfinite native flow candidates")
        mask = support(flat)
        counter["in_support"] += int(mask.sum())
        publish(dict(counter))
        return values

    flow.sample = counted
    try:
        yield counter
    finally:
        if had_instance_method:
            flow.sample = instance_method
        else:
            del flow.sample


def sample_statistics(samples, low, high):
    x = np.asarray(samples)
    low, high = np.asarray(low), np.asarray(high)
    if x.shape != (512, 11) or not np.isfinite(x).all():
        raise ValueError("expected exactly 512 x 11 finite diagnostic samples")
    if np.any(x < low) or np.any(x > high):
        raise ValueError("diagnostic samples outside prior support")
    x = x.astype(np.float64)
    return dict(
        sample_count=512,
        parameter_space="model_prior_coordinates",
        mean=x.mean(0).tolist(),
        std=x.std(0, ddof=1).tolist(),
        quantile_levels=[0.025, 0.5, 0.975],
        quantiles=np.quantile(x, [0.025, 0.5, 0.975], axis=0).tolist(),
    )


def supervise(command, directory, timeout=60.0, env=None):
    """Own exactly one child; preserve incremental diagnostics when it is killed."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    timed_out = False
    with (directory / "worker.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env
        )
        try:
            process.wait(timeout=max(0.001, timeout - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            timed_out = True
            process.kill()
            process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
    result_path = directory / "result.json"
    progress_path = directory / "progress.json"
    result = (
        json.loads(result_path.read_text())
        if result_path.exists()
        else (
            json.loads(progress_path.read_text())
            if progress_path.exists()
            else dict(candidates=None, in_support=None, nonfinite_candidates=None)
        )
    )
    if timed_out:
        result["status"] = "timeout"
    elif process.returncode != 0 or not result_path.exists():
        result["status"] = "error"
    result.update(
        wall_seconds=time.monotonic() - started,
        returncode=process.returncode,
        formal_posterior_ready=False,
        posterior_predictive_status="not_performed",
    )
    total = result.get("candidates")
    result["acceptance_rate"] = result.get("in_support", 0) / total if total else None
    write_json(result_path, result)
    return result


def _state_hash(model):
    digest = hashlib.sha256()
    for key, tensor in sorted(model._neural_net.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def run_worker(model_path, observation_path, seed, directory):
    """Called only by the budget supervisor in the pinned legacy interpreter."""
    import random
    import traceback
    from importlib.metadata import version
    from calibration.mj1_pretrained_model import (
        MODEL_SHA256,
        _sha256,
        _load_native,
        describe_model,
    )

    directory = Path(directory)
    started = time.monotonic()
    progress = dict(
        seed=seed,
        status="loading",
        candidates=None,
        in_support=None,
        nonfinite_candidates=None,
        training_performed=False,
    )
    write_json(directory / "progress.json", progress)
    try:
        if seed not in (0, 1, 2):
            raise ValueError("seed outside approved validation")
        if _sha256(model_path) != MODEL_SHA256:
            raise ValueError("unapproved model SHA256")
        observation = np.load(observation_path, allow_pickle=False)
        if (
            observation.shape != (1, 100)
            or observation.dtype != np.float32
            or not np.isfinite(observation).all()
        ):
            raise ValueError("invalid observation")
        model = _load_native(model_path)
        import torch
        from sbi.inference.posteriors.direct_posterior import DirectPosterior
        from sbi.utils import within_support

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        describe_model(model)
        before = _state_hash(model)
        # No external prior argument: the original saved prior is authoritative.
        posterior = model.build_posterior(sample_with="rejection")
        if type(posterior) is not DirectPosterior:
            raise ValueError("native DirectPosterior required")
        low = model._prior.base_dist.low.detach().cpu().numpy().copy()
        high = model._prior.base_dist.high.detach().cpu().numpy().copy()
        np.testing.assert_array_equal(posterior.prior.base_dist.low.cpu().numpy(), low)
        np.testing.assert_array_equal(
            posterior.prior.base_dist.high.cpu().numpy(), high
        )
        progress.update(
            status="sampling",
            candidates=0,
            in_support=0,
            nonfinite_candidates=0,
            model_sha256=MODEL_SHA256,
            prior_low=low.tolist(),
            prior_high=high.tolist(),
            posterior_class=type(posterior).__name__,
            sampler="native_rejection",
            load_and_build_seconds=time.monotonic() - started,
            versions={
                name: version(name)
                for name in ("sbi", "torch", "nflows", "numpy", "scipy")
            },
        )
        sampling_started = time.monotonic()

        def publish(counts):
            progress.update(
                counts, sampling_seconds=time.monotonic() - sampling_started
            )
            write_json(directory / "progress.json", progress)

        samples = None
        with torch.no_grad():
            try:
                with count_proposals(
                    posterior.posterior_estimator,
                    lambda x: within_support(posterior.prior, x),
                    publish,
                ):
                    samples = posterior.sample(
                        (512,),
                        x=torch.from_numpy(observation),
                        max_sampling_batch_size=1024,
                        show_progress_bars=False,
                    )
                progress["status"] = "completed"
            except CandidateBudgetExceeded as error:
                progress.update(status="candidate_budget_exhausted", reason=str(error))
        progress["sampling_seconds"] = time.monotonic() - sampling_started
        if _state_hash(model) != before or _sha256(model_path) != MODEL_SHA256:
            raise ValueError("model changed during validation")
        np.testing.assert_array_equal(model._prior.base_dist.low.cpu().numpy(), low)
        np.testing.assert_array_equal(model._prior.base_dist.high.cpu().numpy(), high)
        progress.update(
            model_unchanged=True, prior_unchanged=True, returned_sample_count=0
        )
        if samples is not None:
            values = samples.detach().cpu().numpy()
            progress["statistics"] = sample_statistics(values, low, high)
            # Publish a sample file only after all validations; result.json is the success marker.
            with (directory / "samples.tmp").open("wb") as stream:
                np.save(stream, values)
            (directory / "samples.tmp").replace(directory / "samples.npy")
            progress["returned_sample_count"] = len(values)
        write_json(directory / "result.json", progress)
        return 0
    except Exception as error:
        traceback.print_exc()
        progress.update(
            status="error", error_type=type(error).__name__, reason=str(error)
        )
        write_json(directory / "result.json", progress)
        return 1
