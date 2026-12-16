"""The only published inference object for SBI_0.1C.

Why the physical region is a post-filter and not a prior support
----------------------------------------------------------------
``sbi`` builds its posterior through ``transform_to(prior.support)``. A custom
``torch.distributions.constraints.Constraint`` raises
``NotImplementedError: Cannot transform Custom constraints`` and ``build_posterior``
cannot run at all, while ``sbi.utils.BoxUniform.support`` resolves to an
``IndependentTransform``. The training prior in sampling coordinates IS a plain box,
so that is what is handed to ``sbi``; the exact physical region
(``D_geom`` and the non-separable joint ``D_OCV``) is applied here, through the same
``domain_diagnostics`` that generated the dataset. Nothing is ever clipped.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch

from identification_11d.startpoint_prior import domain_diagnostics, validate_prior


ESTIMATOR_SPEC = "estimator_spec.json"
ESTIMATOR_STATE = "estimator.pt"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "model" / "11D" / "SBI_0.1C" / "estimator.pt"
DEFAULT_MAX_SAMPLING_TIME = 600.0

# How many conditions one call into sbi's batched rejection sampler may carry.
#
# ``accept_reject_sample`` advances by ``num_accepted.min()`` over every condition in the
# call, so the *worst* column sets the pace for all of them. Asking for one call over all
# 4,975 holdout columns therefore makes no progress: the worst column sits at a 3.5%
# in-box rate, and the chance that all 4,975 accept at least one draw from a 20-sample
# batch is about 1e-10. Job 38072 spent its entire 600 s budget inside that single call
# and raised. Chunking bounds the gate to this many columns; it also keeps
# ``CONDITION_CHUNK * num_samples`` under sbi's own 2**21 memory cap, so sbi never shrinks
# its sampling batch, and each chunk clears in one pass. The draws themselves are
# unchanged: conditions are sampled independently, so this only decides how many of them
# travel together.
CONDITION_CHUNK = 32


def _pairwise_log_density(log_density):
    """Flatten sbi's leading sample dimension so the contract is one value per pair.

    ``ConditionalDensityEstimator.log_prob`` returns ``(sample_dim, batch_dim)``, and it
    adds ``sample_dim=1`` itself whenever the caller passes plain ``(batch, event)``
    tensors. Leaking that axis to callers invites a silent broadcast, so it is dropped
    here and anything else is refused.
    """
    if log_density.dim() != 2 or log_density.shape[0] != 1:
        raise ValueError(f"expected one log density per theta/x pair, got shape {tuple(log_density.shape)}; "
                         "sample dimensions are not part of this contract")
    return log_density.reshape(-1)


def sampling_bounds(config):
    """The 11x2 sampling-coordinate box that the frozen candidates were drawn from."""
    return validate_prior(config)


def build_prior(config, device="cpu"):
    """A plain, transformable BoxUniform over the sampling box."""
    import sbi.utils

    bounds = validate_prior(config)
    return sbi.utils.BoxUniform(
        low=torch.as_tensor(bounds[:, 0], dtype=torch.float32, device=device),
        high=torch.as_tensor(bounds[:, 1], dtype=torch.float32, device=device),
    )


def physical_domain_mask(theta, config):
    """The authoritative region test: box AND geometry AND joint OCV, never clipping."""
    values = np.asarray(theta, dtype=float)
    if values.ndim != 2 or values.shape[1] != 11:
        raise ValueError("expected an N by 11 model-coordinate matrix")
    return domain_diagnostics(values, config)["valid"]


def _estimator_device(posterior):
    """The device the flow lives on, or CPU when it has no parameter to ask.

    The wrapper has to move caller tensors here itself. ``sbi`` re-homes the condition
    on its unbatched path, but ``sample_batched`` routes the condition straight into the
    flow's embedding net through the rejection loop, so a CPU ``x`` reaching a CUDA
    estimator is a hard RuntimeError rather than a slow path -- which is what killed the
    first posterior-evaluation job.
    """
    try:
        return next(posterior.posterior_estimator.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")


class EndpointDualStreamEmbedding(torch.nn.Module):
    """Dual-stream embedding preserving high-resolution (Q_end, V0) alongside V-shape and condition."""

    def __init__(
        self,
        *,
        input_dim: int,
        output_dim: int = 128,
        q_hidden: int = 64,
        v_hidden: int = 128,
        cond_hidden: int = 128,
        v_dropout: float = 0.05,
        cond_dropout: float = 0.0,
        multiscale_scalars: bool = False,
    ) -> None:
        super().__init__()
        if input_dim < 200:
            raise ValueError(f"endpoint_dual_stream requires input_dim >= 200, got {input_dim}")
        self.input_dim = int(input_dim)
        self.cond_dim = self.input_dim - 200
        self.output_dim = int(output_dim)
        self.multiscale_scalars = bool(multiscale_scalars)
        scalar_in_dim = 11 if self.multiscale_scalars else 4
        self.scalar_net = torch.nn.Sequential(
            torch.nn.Linear(scalar_in_dim, int(q_hidden)),
            torch.nn.SiLU(),
            torch.nn.Linear(int(q_hidden), int(q_hidden)),
            torch.nn.SiLU(),
        )
        self.scalar_skip = torch.nn.Linear(scalar_in_dim, self.output_dim)
        self.v_net = torch.nn.Sequential(
            torch.nn.Linear(100, int(v_hidden)),
            torch.nn.SiLU(),
            torch.nn.Dropout(p=float(v_dropout)),
            torch.nn.Linear(int(v_hidden), int(v_hidden)),
            torch.nn.SiLU(),
        )
        fused_in = int(q_hidden) + int(v_hidden)
        if self.cond_dim > 0:
            cond_layers: list[torch.nn.Module] = [
                torch.nn.Linear(self.cond_dim, int(cond_hidden)),
                torch.nn.SiLU(),
            ]
            if float(cond_dropout) > 0.0:
                cond_layers.append(torch.nn.Dropout(p=float(cond_dropout)))
            cond_layers.extend([
                torch.nn.Linear(int(cond_hidden), int(cond_hidden)),
                torch.nn.SiLU(),
            ])
            self.cond_net: torch.nn.Module | None = torch.nn.Sequential(*cond_layers)
            fused_in += int(cond_hidden)
        else:
            self.cond_net = None
        self.head = torch.nn.Sequential(
            torch.nn.Linear(fused_in, self.output_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(self.output_dim, self.output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_batch = x.dim() == 1
        if squeeze_batch:
            x = x.unsqueeze(0)
        qv = x[:, :200].reshape(x.shape[0], 100, 2)
        q_end = qv[:, -1, 0:1]
        v_curve = qv[:, :, 1]
        v0 = v_curve[:, 0:1]
        if self.multiscale_scalars:
            two_pi = 2.0 * torch.pi
            eight_pi = 8.0 * torch.pi
            scalar_in = torch.cat(
                [
                    q_end,
                    (q_end - 0.88) * 10.0,
                    torch.tanh((q_end - 0.88) * 40.0),
                    torch.sin(two_pi * q_end),
                    torch.cos(two_pi * q_end),
                    torch.sin(eight_pi * q_end),
                    torch.cos(eight_pi * q_end),
                    v0,
                    (v0 - 0.96) * 20.0,
                    v_curve[:, 50:51],
                    v_curve[:, 85:86],
                ],
                dim=-1,
            )
        else:
            scalar_in = torch.cat(
                [
                    q_end,
                    (q_end - 0.88) * 10.0,
                    v0,
                    (v0 - 0.96) * 20.0,
                ],
                dim=-1,
            )
        parts = [self.scalar_net(scalar_in), self.v_net(v_curve)]
        if self.cond_net is not None:
            parts.append(self.cond_net(x[:, 200:]))
        out = self.head(torch.cat(parts, dim=-1)) + self.scalar_skip(scalar_in)
        return out.squeeze(0) if squeeze_batch else out


def build_network_builder(spec):
    """Return the ``ConditionalEstimatorBuilder`` that ``sbi`` calls with the training data.

    The builder is a closure: ``sbi`` invokes it once, with the training ``(theta, x)``
    tensors, so that any z-scoring transform is fitted on exactly that data and then
    travels inside the state dict.
    """
    from sbi.neural_nets import posterior_nn
    from sbi.neural_nets.embedding_nets import FCEmbedding

    embedding = spec["embedding"]
    kind = embedding["kind"]
    if kind == "fc":
        embedding_net: torch.nn.Module = FCEmbedding(
            input_dim=embedding["input_dim"],
            output_dim=embedding["output_dim"],
            num_layers=embedding["num_layers"],
            num_hiddens=embedding["num_hiddens"],
        )
    elif kind == "endpoint_dual_stream":
        embedding_net = EndpointDualStreamEmbedding(
            input_dim=int(embedding["input_dim"]),
            output_dim=int(embedding.get("output_dim", 128)),
            q_hidden=int(embedding.get("q_hidden", 64)),
            v_hidden=int(embedding.get("v_hidden", 128)),
            cond_hidden=int(embedding.get("cond_hidden", 128)),
            v_dropout=float(embedding.get("v_dropout", 0.05)),
            cond_dropout=float(embedding.get("cond_dropout", 0.0)),
            multiscale_scalars=bool(embedding.get("multiscale_scalars", False)),
        )
    else:
        raise ValueError(f"unsupported embedding kind: {kind}")
    return posterior_nn(
        model=spec["model"],
        z_score_theta=spec["z_score_theta"],
        z_score_x=spec["z_score_x"],
        hidden_features=spec["hidden_features"],
        num_transforms=spec["num_transforms"],
        num_bins=spec["num_bins"],
        embedding_net=embedding_net,
    )


def build_estimator(spec, device="cpu"):
    """Rebuild the flow from its recorded spec, then let the caller load the state dict.

    The probe values are throwaway: every z-scoring location and scale is a buffer in
    the state dict, so :meth:`load` overwrites them. A zero probe cannot poison the
    reconstruction because ``z_standardization`` clamps the standard deviation at
    ``min_std``.

    The result is a *reconstruction template only*. Its flow was fitted on the probe, so
    it maps every draw back to the probe value itself -- with the zero probe that is the
    origin, which lies outside the sampling box in 9 of the 11 coordinates, and sampling
    from it degenerates. Use :func:`build_network_builder` with real training data.
    """
    builder = build_network_builder(spec)
    probe_theta = torch.zeros(2, 11, dtype=torch.float32)
    probe_x = torch.zeros(2, spec["embedding"]["input_dim"], dtype=torch.float32)
    return builder(probe_theta, probe_x).to(device)


class Sbi0p1cPosterior:
    """Region-aware wrapper around sbi's DirectPosterior.

    ``sbi`` only enforces the sampling box. Every sample and every log-prob here is
    additionally masked through :func:`physical_domain_mask`, and the out-of-region
    leakage fraction is reported rather than hidden.
    """

    def __init__(self, posterior, config, *, apply_region=True, overdraw=4.0, max_rounds=64, device=None):
        if not apply_region:
            raise ValueError("the physical region filter is part of the published contract and cannot be disabled")
        self._posterior = posterior
        self._config = config
        self._overdraw = float(overdraw)
        self._max_rounds = int(max_rounds)
        self._device = torch.device(device) if device is not None else _estimator_device(posterior)
        self.region_applied = True
        self.leakage = None

    @property
    def device(self):
        """Where the estimator lives. Every entry point moves its arguments here first."""
        return self._device

    @property
    def prior(self):
        return self._posterior.prior

    @property
    def posterior_estimator(self):
        return self._posterior.posterior_estimator

    def _mask(self, draws):
        flat = draws.detach().cpu().numpy().reshape(-1, 11)
        return physical_domain_mask(flat, self._config).reshape(draws.shape[:-1])

    def _note_leakage(self, drawn, kept):
        fraction = 0.0 if drawn == 0 else 1.0 - kept / drawn
        self.leakage = fraction if self.leakage is None else max(self.leakage, fraction)

    def _draw_columns(self, total, x, *, reject_outside_prior, max_sampling_time, show_progress_bars):
        """Draw ``total`` samples per column, giving sbi a bounded batch of columns at a time."""
        request = max(1, int(np.ceil(total * self._overdraw)))
        pieces = []
        for start in range(0, x.shape[0], CONDITION_CHUNK):
            pieces.append(self._posterior.sample_batched(
                (request,), x[start:start + CONDITION_CHUNK],
                reject_outside_prior=reject_outside_prior, max_sampling_time=max_sampling_time,
                return_partial_on_timeout=False, show_progress_bars=show_progress_bars))
        return torch.cat(pieces, dim=1)

    def sample_batched(self, sample_shape, x, *, reject_outside_prior=True,
                       max_sampling_time=DEFAULT_MAX_SAMPLING_TIME, show_progress_bars=False):
        """Draw ``sample_shape`` region-valid samples per row of ``x``; returns (S, B, 11).

        ``max_sampling_time`` bounds each inner draw, and it applies per condition chunk
        rather than to the whole call -- see ``CONDITION_CHUNK``. ``sbi`` only stops
        rejecting once it has enough samples inside the prior box, and with ``None`` that
        loop has no exit at all: a flow that puts its mass outside the box would spin until
        the allocation is killed. The default turns that into a raised error.
        """
        shape = tuple(sample_shape)
        if len(shape) != 1:
            raise ValueError("sample_batched expects a single sample dimension")
        total = int(shape[0])
        if total < 1:
            raise ValueError("sample_shape must be positive")
        x = torch.as_tensor(x, dtype=torch.float32).reshape(-1, 200).to(self._device)
        columns = x.shape[0]
        pools = [[] for _ in range(columns)]
        drawn = kept = 0
        for _ in range(self._max_rounds):
            if all(sum(p.shape[0] for p in pool) >= total for pool in pools):
                break
            draws = self._draw_columns(total, x, reject_outside_prior=reject_outside_prior,
                                       max_sampling_time=max_sampling_time,
                                       show_progress_bars=show_progress_bars)
            valid = self._mask(draws)
            drawn += valid.size
            kept += int(valid.sum())
            for column in range(columns):
                accepted = draws[valid[:, column], column]
                if accepted.shape[0]:
                    pools[column].append(accepted)
        counts = [int(sum(p.shape[0] for p in pool)) for pool in pools]
        if min(counts) < total:
            self._note_leakage(drawn, kept)
            raise RuntimeError(f"could not draw {total} region-valid samples per observation after "
                               f"{self._max_rounds} rounds; in-region fraction {kept / max(drawn, 1):.4f}")
        self._note_leakage(drawn, kept)
        return torch.stack([torch.cat(pool)[:total] for pool in pools], dim=1)

    def sample(self, sample_shape=torch.Size([]), x=None, *, reject_outside_prior=True,
               max_sampling_time=DEFAULT_MAX_SAMPLING_TIME, show_progress_bars=False):
        shape = tuple(sample_shape) if not isinstance(sample_shape, int) else (sample_shape,)
        if len(shape) == 0:
            single = True
            total = 1
        else:
            single, total = False, int(np.prod(shape))
        observations = torch.zeros(1, 200, dtype=torch.float32) if x is None else torch.as_tensor(
            x, dtype=torch.float32).reshape(1, 200)
        observations = observations.to(self._device)
        draws = self.sample_batched((total,), observations, reject_outside_prior=reject_outside_prior,
                                    max_sampling_time=max_sampling_time, show_progress_bars=show_progress_bars)
        draws = draws[:, 0]
        return draws[0] if single else draws.reshape(shape + (11,))

    def estimator_log_prob(self, theta, x):
        """Raw per-pair conditional density, one value per pair, with no region masking."""
        theta = torch.as_tensor(theta, dtype=torch.float32).reshape(-1, 11).to(self._device)
        x = torch.as_tensor(x, dtype=torch.float32).reshape(theta.shape[0], 200).to(self._device)
        return _pairwise_log_density(self._posterior.posterior_estimator.log_prob(theta, x))

    def log_prob(self, theta, x=None, *, norm_posterior=False):
        """Region-masked log density, one value per pair. Outside the physical region: -inf."""
        theta_tensor = torch.as_tensor(theta, dtype=torch.float32).to(self._device)
        values = theta_tensor.detach().cpu().numpy().reshape(-1, 11)
        inside = torch.as_tensor(physical_domain_mask(values, self._config), device=self._device)
        x_tensor = None if x is None else torch.as_tensor(x, dtype=torch.float32).to(self._device)
        flat = _pairwise_log_density(self._posterior.posterior_estimator.log_prob(theta_tensor.reshape(-1, 11),
                                                                                  x_tensor))
        return torch.where(inside, flat, torch.full_like(flat, float("-inf")))

    def save(self, directory, spec, *, state_dict=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ESTIMATOR_SPEC).write_text(json.dumps(spec, indent=2) + "\n")
        state = self._posterior.posterior_estimator.state_dict() if state_dict is None else state_dict
        torch.save(state, directory / ESTIMATOR_STATE)

    @classmethod
    def _default_snapshot_spec(cls, config):
        from project_paths import PROJECT_ROOT, results_root

        results_spec = results_root() / "11D" / "training" / ESTIMATOR_SPEC
        if results_spec.is_file():
            return json.loads(results_spec.read_text())
        train_cfg_path = PROJECT_ROOT / "configs" / "sbi_0p1c_posterior.json"
        flow = json.loads(train_cfg_path.read_text())["flow"]
        return {
            "model": flow["model"],
            "z_score_theta": flow["z_score_theta"],
            "z_score_x": flow["z_score_x"],
            "hidden_features": flow["hidden_features"],
            "num_transforms": flow["num_transforms"],
            "num_bins": flow["num_bins"],
            "embedding": dict(flow["embedding"]),
            "parameter_count": 11,
            "observation_dim": 200,
            "sampling_bounds": [[float(low), float(high)] for low, high in sampling_bounds(config)],
        }

    @classmethod
    def load(cls, directory, config, *, device="cpu", model_path=None, **kwargs):
        from sbi.inference.posteriors.direct_posterior import DirectPosterior

        directory = Path(directory)
        spec_path = directory / ESTIMATOR_SPEC
        if spec_path.is_file():
            spec = json.loads(spec_path.read_text())
        elif directory.resolve() == DEFAULT_MODEL_PATH.parent.resolve() and (directory / ESTIMATOR_STATE).is_file():
            spec = cls._default_snapshot_spec(config)
        else:
            spec = json.loads(spec_path.read_text())
        estimator = build_estimator(spec, device)
        if model_path is None:
            local = directory / ESTIMATOR_STATE
            model_root = Path(os.environ.get("BETABATTERY_MODEL_DIR", DEFAULT_MODEL_PATH.parents[2]))
            model_path = local if local.is_file() else model_root / "11D" / "SBI_0.1C" / ESTIMATOR_STATE
        state_file = Path(model_path)
        estimator.load_state_dict(torch.load(state_file, map_location=device, weights_only=True))
        estimator.eval()
        return cls(DirectPosterior(posterior_estimator=estimator, prior=build_prior(config, device)), config,
                   device=device, **kwargs)
