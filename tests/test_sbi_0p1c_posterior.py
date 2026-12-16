import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data_processing.mj1_raw_qv import load_config
from identification_11d.startpoint_posterior import (CONDITION_CHUNK, Sbi0p1cPosterior, build_estimator, build_network_builder,
                                            build_prior, physical_domain_mask, sampling_bounds)
from identification_11d.startpoint_prior import domain_diagnostics, sample_prior

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/sbi_0p1c_prior.json"
SPEC = {
    "model": "nsf", "z_score_theta": "independent", "z_score_x": "none",
    "hidden_features": 16, "num_transforms": 2, "num_bins": 4,
    "embedding": {"kind": "fc", "input_dim": 200, "output_dim": 8, "num_layers": 2, "num_hiddens": 16},
}


@pytest.fixture(scope="module")
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture(scope="module")
def points(config):
    theta, _ = sample_prior(config, 6, seed=11, max_proposals=200000)
    x = torch.as_tensor(np.random.default_rng(5).random((6, 200)), dtype=torch.float32)
    return theta, x


def fitted_estimator(config, spec=None, *, count=64, seed=3):
    """Build a flow whose z-scoring was fitted on real prior draws.

    ``build_estimator`` is a reconstruction template for ``load``: its probe makes every
    draw collapse onto the probe value, and the zero probe lies outside the sampling box
    in 9 of the 11 coordinates, so anything that *samples* it would be rejected forever by
    sbi's prior-support loop. The weights here are still at their initial values, but the
    transform is real, so draws land at the prior's scale and in-region draws exist.
    """
    theta, _ = sample_prior(config, count, seed=seed, max_proposals=200000)
    x = np.random.default_rng(seed).random((count, 200)).astype(np.float32)
    builder = build_network_builder(SPEC if spec is None else spec)
    return builder(torch.as_tensor(theta, dtype=torch.float32), torch.as_tensor(x))


@pytest.fixture(scope="module")
def posterior(config):
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    return Sbi0p1cPosterior(
        DirectPosterior(posterior_estimator=fitted_estimator(config), prior=build_prior(config)), config)


def test_physical_region_matches_the_prior_domain_diagnostics(config):
    theta, _ = sample_prior(config, 8, seed=1, max_proposals=200000)
    assert np.array_equal(physical_domain_mask(theta, config), domain_diagnostics(theta, config)["valid"])
    assert physical_domain_mask(theta, config).all()


def test_physical_region_rejects_a_wrong_shape(config):
    with pytest.raises(ValueError, match="N by 11"):
        physical_domain_mask(np.zeros((4, 12)), config)
    with pytest.raises(ValueError, match="N by 11"):
        physical_domain_mask(np.zeros(11), config)


def test_sampling_bounds_are_the_registered_box(config):
    bounds = sampling_bounds(config)
    assert bounds.shape == (11, 2) and np.all(bounds[:, 0] < bounds[:, 1])


def test_the_region_filter_cannot_be_switched_off(config):
    with pytest.raises(ValueError, match="cannot be disabled"):
        Sbi0p1cPosterior(None, config, apply_region=False)


def test_log_densities_are_one_value_per_pair(config, points, posterior):
    """sbi returns ``(sample_dim=1, batch)``; that axis must not reach the caller."""
    theta, x = points
    assert posterior.log_prob(theta, x).shape == (len(theta),)
    assert posterior.estimator_log_prob(theta, x).shape == (len(theta),)
    assert posterior.log_prob(theta, x[:1]).shape == (len(theta),)


def test_log_prob_is_infinite_outside_the_region(config, points, posterior):
    theta, x = points
    inside = posterior.log_prob(theta, x)
    assert torch.isfinite(inside).all()
    outside = theta.copy()
    outside[0, 0] = 0.0  # 10**0 m^2/s: far outside the sampled box
    plotted = posterior.log_prob(outside, x)
    assert plotted[0].isneginf()
    assert torch.allclose(plotted[1:], inside[1:])
    # The mask is ours; the raw estimator is left untouched so the density can be inspected.
    assert torch.isfinite(posterior.estimator_log_prob(outside, x)).all()


def test_sampling_returns_region_valid_draws_and_records_leakage(config, points, posterior):
    theta, x = points
    draws = posterior.sample_batched((8,), x, show_progress_bars=False)
    assert draws.shape == (8, theta.shape[0], 11)
    assert physical_domain_mask(draws.reshape(-1, 11).numpy(), config).all()
    assert posterior.region_applied is True
    assert 0.0 <= posterior.leakage <= 1.0
    flat = posterior.sample((5,), x[:1], show_progress_bars=False)
    assert flat.shape == (5, 11)
    assert physical_domain_mask(flat.numpy(), config).all()


def test_sampling_rejects_a_multi_axis_sample_shape(config, points, posterior):
    _, x = points
    with pytest.raises(ValueError, match="single sample dimension"):
        posterior.sample_batched((2, 3), x, show_progress_bars=False)


class _DeviceRecorder(torch.nn.Module):
    """A stand-in estimator whose only job is to report where its arguments arrived.

    This test environment is CPU-only, so a CUDA regression cannot be reproduced
    directly. One parameter on the meta device moves the estimator's device off CPU
    without running any arithmetic, which is enough to see the hand-off: job 38068 died
    because the wrapper passed a CPU ``x`` to a CUDA estimator, and meta observes the
    same mistake.
    """

    def __init__(self, device):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1, device=device))
        self.seen = {}

    def log_prob(self, theta, x):
        self.seen["theta"], self.seen["x"] = theta.device, x.device
        return torch.zeros(1, theta.shape[0])


def test_sampling_puts_the_observation_on_the_estimators_device(config, monkeypatch):
    """A holdout batch left on CPU reached a CUDA flow and killed job 38068."""
    estimator = _DeviceRecorder("meta")
    seen = {}

    class _Inner:
        def sample_batched(self, shape, x, **kwargs):
            seen["x"] = x.device
            return torch.zeros((shape[0], x.shape[0], 11))

    posterior = Sbi0p1cPosterior(SimpleNamespace(posterior_estimator=estimator,
                                                 sample_batched=_Inner().sample_batched), config)
    monkeypatch.setattr(posterior, "_mask", lambda draws: np.ones(draws.shape[:-1], dtype=bool))
    posterior.sample_batched((2,), torch.zeros(3, 200))
    assert seen["x"] == torch.device("meta")


def test_log_density_puts_both_arguments_on_the_estimators_device(config):
    estimator = _DeviceRecorder("meta")
    posterior = Sbi0p1cPosterior(SimpleNamespace(posterior_estimator=estimator), config)
    posterior.estimator_log_prob(np.zeros((3, 11)), np.zeros((3, 200)))
    assert estimator.seen["theta"] == torch.device("meta")
    assert estimator.seen["x"] == torch.device("meta")


def test_sampling_hands_sbi_a_bounded_number_of_conditions_per_call(config):
    """sbi's rejection loop advances by the *worst* condition in the call, so handing it all
    4,975 holdout columns at once makes no progress: job 38072 spent its whole 600 s budget
    there and raised. The wrapper now calls sbi with a bounded batch of columns."""
    sizes = []

    class _Inner:
        def sample_batched(self, shape, x, **kwargs):
            sizes.append(x.shape[0])
            return torch.zeros((shape[0], x.shape[0], 11))

    posterior = Sbi0p1cPosterior(SimpleNamespace(posterior_estimator=_DeviceRecorder("cpu"),
                                                 sample_batched=_Inner().sample_batched), config)
    monkeypatch_free = lambda draws: np.ones(draws.shape[:-1], dtype=bool)
    posterior._mask = monkeypatch_free
    draws = posterior.sample_batched((3,), torch.zeros(100, 200))
    assert draws.shape == (3, 100, 11)
    assert max(sizes) <= CONDITION_CHUNK
    assert sum(sizes) == 100, "every column is drawn exactly once in a round"


def test_chunked_sampling_keeps_each_column_in_its_own_place(config):
    """Chunking splits the condition axis; a mix-up there would silently mis-assign columns."""
    columns = 100

    class _Inner:
        def sample_batched(self, shape, x, **kwargs):
            tagged = x[:, 0].reshape(1, -1, 1).expand(shape[0], -1, 1)
            return tagged.repeat(1, 1, 11)

    posterior = Sbi0p1cPosterior(SimpleNamespace(posterior_estimator=_DeviceRecorder("cpu"),
                                                 sample_batched=_Inner().sample_batched), config)
    posterior._mask = lambda draws: np.ones(draws.shape[:-1], dtype=bool)
    x = torch.zeros(columns, 200)
    x[:, 0] = torch.arange(columns, dtype=torch.float32)
    draws = posterior.sample_batched((2,), x)
    for column in range(columns):
        assert (draws[:, column, :] == column).all(), f"column {column} came back mis-assigned"


def test_sampling_gives_up_instead_of_hanging_when_the_flow_leaves_the_box(config, points):
    """sbi's prior-support loop only ends once it has enough accepted draws."""
    from sbi.inference.posteriors.direct_posterior import DirectPosterior

    _, x = points
    degenerate = Sbi0p1cPosterior(
        DirectPosterior(posterior_estimator=build_estimator(SPEC), prior=build_prior(config)), config)
    with pytest.raises(RuntimeError, match="max_sampling_time"):
        degenerate.sample_batched((4,), x, max_sampling_time=0.05, show_progress_bars=False)


def test_save_and_load_round_trip_preserves_the_conditional_density(config, points, tmp_path, posterior):
    theta, x = points
    posterior.save(tmp_path, SPEC)
    assert json.loads((tmp_path / "estimator_spec.json").read_text()) == SPEC
    restored = Sbi0p1cPosterior.load(tmp_path, config)
    assert torch.allclose(restored.estimator_log_prob(theta, x), posterior.estimator_log_prob(theta, x))
    assert torch.allclose(restored.log_prob(theta, x), posterior.log_prob(theta, x))


def test_build_network_builder_refuses_an_unsupported_embedding():
    with pytest.raises(ValueError, match="unsupported embedding kind"):
        build_network_builder(dict(SPEC, embedding=dict(SPEC["embedding"], kind="cnn")))


def test_the_reconstruction_template_keeps_sbis_own_sample_axis(config):
    """``build_estimator`` is only ever a template for ``load``; its raw shape is sbi's."""
    estimator = build_estimator(SPEC)
    assert estimator.input_shape == (11,) and estimator.condition_shape == (200,)
    probe_theta, probe_x = torch.zeros(3, 11), torch.zeros(3, 200)
    log_prob = estimator.log_prob(probe_theta, probe_x)
    assert log_prob.shape == (1, 3) and torch.isfinite(log_prob).all()
    degenerate = estimator.sample((2,), condition=probe_x[:1]).detach().numpy().reshape(-1, 11)
    assert not physical_domain_mask(degenerate, config).any()


@pytest.mark.skipif(
    not (ROOT / "model" / "11D" / "SBI_0.1C" / "estimator.pt").is_file(),
    reason="legacy SBI_0.1C snapshot model is no longer in model/11D (only the current conditional 11D model is kept)",
)
def test_load_default_snapshot_model_dir_without_local_spec(config, monkeypatch, tmp_path):
    """Frozen model/11D/SBI_0.1C loads both with results/ and in portable checkouts."""
    model_dir = ROOT / "model" / "11D" / "SBI_0.1C"
    # Even when BETABATTERY_RESULTS_DIR has no results/11D/training/estimator_spec.json,
    # the registered flow config constructs the matching spec without altering model/.
    monkeypatch.setenv("BETABATTERY_RESULTS_DIR", str(tmp_path / "absent_results"))
    posterior = Sbi0p1cPosterior.load(model_dir, config, device="cpu")
    obs_path = ROOT / "data" / "LG_MJ1" / "observations" / "cell_8" / "rpt_100" / "observation_qv.npy"
    qv_obs = np.load(obs_path).astype(np.float32)
    x_probe = torch.as_tensor(qv_obs.reshape(1, 200), dtype=torch.float32)
    draws = posterior.sample((2,), x=x_probe, max_sampling_time=30.0, show_progress_bars=False)
    assert draws.shape == (2, 11)
    assert physical_domain_mask(draws.numpy(), config).all()

    with pytest.raises(FileNotFoundError):
        Sbi0p1cPosterior.load(tmp_path / "missing_arbitrary_dir", config, device="cpu")
