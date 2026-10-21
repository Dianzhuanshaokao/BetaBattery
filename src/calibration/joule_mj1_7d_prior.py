"""Torch distribution for the registered Li et al. (2025) 7D log10 prior.

The density is defined with respect to the seven registered log10 coordinates.
Physical-unit transforms and their Jacobians belong to a separate decoding step.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch.distributions import constraints
from torch.distributions.distribution import Distribution

from degradation.li2025_7d_parameters import TriangularLogParameter, load_li2025_7d_prior


class JouleMj1SevenDPrior(Distribution):
    """Independent bounded triangular marginals in registered log10 order.

    ``generator`` is required so neither construction nor sampling reads or
    changes PyTorch's global random state. The distribution keeps using that
    generator across calls, which also lets standard PyTorch consumers call
    ``sample(sample_shape)`` without an extra keyword argument.
    """

    arg_constraints: dict[str, constraints.Constraint] = {}
    has_rsample = False

    def __init__(
        self,
        *,
        generator: torch.Generator,
        validate_args: bool | None = None,
    ) -> None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("generator must be an explicit torch.Generator")

        self.specs: tuple[TriangularLogParameter, ...] = load_li2025_7d_prior()
        if len(self.specs) != 7:
            raise ValueError(f"expected seven registered prior coordinates, got {len(self.specs)}")
        self._generator = generator
        self._device = generator.device
        self._lower = torch.tensor(
            [spec.lower for spec in self.specs], dtype=torch.float64, device=self._device
        )
        self._mode = torch.tensor(
            [spec.mode for spec in self.specs], dtype=torch.float64, device=self._device
        )
        self._upper = torch.tensor(
            [spec.upper for spec in self.specs], dtype=torch.float64, device=self._device
        )
        super().__init__(
            batch_shape=torch.Size(), event_shape=torch.Size((7,)), validate_args=validate_args
        )

    @property
    def support(self) -> constraints.Constraint:
        return constraints.independent(constraints.interval(self._lower, self._upper), 1)

    @property
    def mean(self) -> torch.Tensor:
        return (self._lower + self._mode + self._upper) / 3.0

    @property
    def variance(self) -> torch.Tensor:
        width = self._upper - self._lower
        offset = self._mode - self._lower
        return (width.square() + offset.square() - width * offset) / 18.0

    def sample(self, sample_shape: torch.Size = torch.Size()) -> torch.Tensor:
        sample_shape = torch.Size(sample_shape)
        shape = sample_shape + self.event_shape
        with torch.no_grad():
            uniforms = torch.rand(
                shape,
                dtype=torch.float64,
                device=self._device,
                generator=self._generator,
            )
            width = self._upper - self._lower
            split = (self._mode - self._lower) / width
            left = self._lower + torch.sqrt(uniforms * width * (self._mode - self._lower))
            right = self._upper - torch.sqrt(
                (1.0 - uniforms) * width * (self._upper - self._mode)
            )
            return torch.where(uniforms < split, left, right)

    def log_prob(self, value: torch.Tensor | Sequence[float]) -> torch.Tensor:
        value = torch.as_tensor(value, dtype=torch.float64, device=self._device)
        if value.ndim == 0 or value.shape[-1] != self.event_shape[0]:
            raise ValueError(
                f"log_prob expects values with last dimension {self.event_shape[0]} (7D event)"
            )

        coordinate_valid = (
            torch.isfinite(value) & (value >= self._lower) & (value <= self._upper)
        )
        valid = coordinate_valid.all(dim=-1)
        safe_value = torch.where(coordinate_valid, value, self._mode)
        log_densities = []
        log_two = value.new_tensor(2.0).log()

        for index, spec in enumerate(self.specs):
            coordinate = safe_value[..., index]
            lower = self._lower[index]
            mode = self._mode[index]
            upper = self._upper[index]
            width = upper - lower

            if spec.mode == spec.lower:
                log_density = (
                    log_two
                    + (upper - coordinate).log()
                    - width.log()
                    - (upper - mode).log()
                )
            elif spec.mode == spec.upper:
                log_density = (
                    log_two
                    + (coordinate - lower).log()
                    - width.log()
                    - (mode - lower).log()
                )
            else:
                left = (
                    log_two
                    + (coordinate - lower).log()
                    - width.log()
                    - (mode - lower).log()
                )
                right = (
                    log_two
                    + (upper - coordinate).log()
                    - width.log()
                    - (upper - mode).log()
                )
                log_density = torch.where(coordinate <= mode, left, right)
            log_densities.append(log_density)

        joint = torch.stack(log_densities, dim=-1).sum(dim=-1)
        return torch.where(valid, joint, torch.full_like(joint, -torch.inf))
