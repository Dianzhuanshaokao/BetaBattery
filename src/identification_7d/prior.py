"""Li et al. (2025) seven-dimensional ageing parameter contract.

This module handles prior coordinates and parameter-key assignment only. A
caller must provide a complete, scientifically qualified PyBaMM parameter set;
the module does not select or fill missing cell/mechanics parameters.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.distributions import Distribution, constraints


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRIOR_PATH = PROJECT_ROOT / "configs" / "internal" / "joule_mj1_7d_prior_margins.json"
DEFAULT_SOURCE_AUDIT_PATH = (
    PROJECT_ROOT / "results" / "7D" / "degradation_priors" / "li2025_7d_source_audit.json"
)
PARAMETER_ORDER = (
    "sei_lithium_diffusivity",
    "inner_outer_sei_partial_molar_volume",
    "dead_lithium_decay_constant",
    "plating_rate_constant",
    "positive_lam_rate",
    "negative_lam_rate",
    "negative_cracking_rate_factor",
)

REFERENCE_TEMPERATURE_K = 298.15
FROZEN_PARAMETER_ALIASES: Mapping[str, tuple[str, ...]] = {
    "Ambient temperature [K]": ("Ambient temperature [K]",),
    "Initial temperature [K]": ("Initial temperature [K]",),
    "Reference temperature [K]": ("Reference temperature [K]",),
    "SEI growth activation energy [J.mol-1]": (
        "SEI growth activation energy [J.mol-1]",
    ),
    "Negative electrode diffusivity activation energy [J.mol-1]": (
        "Negative particle diffusivity activation energy [J.mol-1]",
        "Negative electrode diffusivity activation energy [J.mol-1]",
        "Negative electrode diffusion activation energy [J.mol-1]",
    ),
}


class Li2025SevenDParameterError(ValueError):
    """Raised when the registered 7D parameter contract is malformed."""


# Explicit, context-local (thread- and task-isolated) scope for outside-prior
# *diagnostic* probes. Nothing registers a prior coordinate outside the frozen
# margins; this only lets a caller that opted in at the simulation entry run one
# labelled feasibility probe instead of silently clipping. Every consumer must
# still reject non-finite or non-positive physical values.
_OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH: ContextVar[int] = ContextVar(
    "_outside_registered_prior_diagnostic_depth", default=0
)


@contextmanager
def outside_registered_7d_prior_diagnostic() -> Iterator[None]:
    """Allow finite out-of-box log10 coordinates for one explicit diagnostic probe.

    The scope is stored in a ``ContextVar`` so concurrent threads never inherit
    a diagnostic exemption. The registered prior, production posterior sampling,
    and every default call path stay strict. Use only from an entry point that
    records ``outside_registered_li2025_prior=True`` in its outputs.
    """
    token = _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.set(
        _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.get() + 1
    )
    try:
        yield
    finally:
        _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.reset(token)


@contextmanager
def strict_registered_7d_prior() -> Iterator[None]:
    """Enforce registered Li2025 bounds even inside an ambient diagnostic scope."""
    token = _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.set(0)
    try:
        yield
    finally:
        _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.reset(token)


def outside_registered_7d_prior_diagnostic_active() -> bool:
    """Report whether an outside-prior diagnostic scope is currently active."""
    return _OUTSIDE_REGISTERED_PRIOR_DIAGNOSTIC_DEPTH.get() > 0


def is_outside_registered_li2025_7d_prior(
    log10_values: Sequence[float] | Mapping[str, float],
    *,
    prior_path: str | Path = DEFAULT_PRIOR_PATH,
) -> bool:
    """Return True iff finite 7D log10 coordinates lie outside the registered box.

    This check is independent of any active diagnostic scope so callers can
    always record provenance truthfully from the actual parameter vector.
    """
    specs = load_li2025_7d_prior(prior_path)
    array = _ordered_log10_vector(
        log10_values, specs, allow_outside_registered_prior=True
    )
    lower = np.asarray([spec.lower for spec in specs], dtype=float)
    upper = np.asarray([spec.upper for spec in specs], dtype=float)
    return bool(np.any(array < lower) or np.any(array > upper))


@dataclass(frozen=True)
class TriangularLogParameter:
    name: str
    targets: tuple[str, ...]
    lower: float
    mode: float
    upper: float


def load_li2025_7d_prior(
    path: str | Path = DEFAULT_PRIOR_PATH,
) -> tuple[TriangularLogParameter, ...]:
    """Load the sole registered prior without duplicating its numerical values."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Li2025SevenDParameterError(f"cannot load 7D prior: {exc}") from exc
    if not isinstance(payload, list):
        raise Li2025SevenDParameterError("7D prior must be a JSON list")

    names = tuple(entry.get("name") for entry in payload if isinstance(entry, dict))
    if len(names) != len(payload) or names != PARAMETER_ORDER:
        raise Li2025SevenDParameterError(
            f"7D prior parameter order must be {PARAMETER_ORDER}; got {names}"
        )

    specs: list[TriangularLogParameter] = []
    for entry in payload:
        if entry.get("transform") != "log10" or entry.get("prior_type") != "triangular":
            raise Li2025SevenDParameterError(
                f"{entry['name']} must use a log10 triangular prior"
            )
        try:
            bounds = entry["bounds"]
            raw_targets = entry["targets"]
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError("bounds must have two entries")
            if not isinstance(raw_targets, list):
                raise ValueError("targets must be a list")
            lower, mode, upper = float(bounds[0]), float(entry["center"]), float(bounds[1])
            targets = tuple(str(target) for target in raw_targets)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise Li2025SevenDParameterError(
                f"malformed prior entry for {entry['name']}"
            ) from exc
        if (
            not np.isfinite([lower, mode, upper]).all()
            or not lower < upper
            or not lower <= mode <= upper
            or not targets
            or any(not target for target in targets)
        ):
            raise Li2025SevenDParameterError(
                f"invalid support, mode, or PyBaMM targets for {entry['name']}"
            )
        specs.append(TriangularLogParameter(entry["name"], targets, lower, mode, upper))
    return tuple(specs)


def _load_frozen_activation_energies(
    *,
    source_audit_path: str | Path | None = None,
) -> dict[str, float]:
    """Load the registered 25 °C context values from the source audit."""
    path = DEFAULT_SOURCE_AUDIT_PATH if source_audit_path is None else Path(source_audit_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        context = payload["frozen_25c_context"]
        values = {
            "SEI growth activation energy [J.mol-1]": float(
                context["sei_growth_activation_energy_j_per_mol"]
            ),
            "Negative electrode diffusivity activation energy [J.mol-1]": float(
                context["negative_solid_diffusivity_activation_energy_j_per_mol"]
            ),
        }
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise Li2025SevenDParameterError(
            f"cannot load frozen activation energies from source audit: {exc}"
        ) from exc
    if not np.isfinite(list(values.values())).all() or any(value < 0 for value in values.values()):
        raise Li2025SevenDParameterError("source audit contains invalid frozen activation energies")
    return values


def _ordered_log10_vector(
    values: Sequence[float] | Mapping[str, float],
    specs: tuple[TriangularLogParameter, ...],
    *,
    allow_outside_registered_prior: bool = False,
) -> np.ndarray:
    if isinstance(values, Mapping):
        expected = set(PARAMETER_ORDER)
        actual = set(values)
        if actual != expected:
            raise Li2025SevenDParameterError(
                f"7D parameter names must match the registered order; "
                f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
            )
        array = np.asarray([values[name] for name in PARAMETER_ORDER], dtype=float)
    else:
        array = np.asarray(values, dtype=float)
    if array.shape != (len(specs),) or not np.isfinite(array).all():
        raise Li2025SevenDParameterError(
            f"expected {len(specs)} finite log10 coordinates, got shape {array.shape}"
        )
    if allow_outside_registered_prior or outside_registered_7d_prior_diagnostic_active():
        return array
    lower = np.asarray([spec.lower for spec in specs])
    upper = np.asarray([spec.upper for spec in specs])
    if np.any(array < lower) or np.any(array > upper):
        raise Li2025SevenDParameterError("7D log10 coordinates are outside the registered prior")
    return array


def encode_li2025_7d(physical_values: Mapping[str, float]) -> np.ndarray:
    """Encode seven positive physical parameter values in registered log10 order."""
    if set(physical_values) != set(PARAMETER_ORDER):
        raise Li2025SevenDParameterError("physical parameter names must match the 7D contract")
    physical = np.asarray([physical_values[name] for name in PARAMETER_ORDER], dtype=float)
    if not np.isfinite(physical).all() or np.any(physical <= 0):
        raise Li2025SevenDParameterError("7D physical parameter values must be finite and positive")
    coordinates = np.log10(physical)
    return _ordered_log10_vector(coordinates, load_li2025_7d_prior())


def decode_li2025_7d(
    log10_values: Sequence[float] | Mapping[str, float],
    *,
    allow_outside_registered_prior: bool = False,
) -> dict[str, float]:
    """Decode registered log10 coordinates to positive physical parameter values.

    ``allow_outside_registered_prior`` is a keyword-only diagnostic opt-in; it
    grants no new support to the registered prior and still requires finite,
    positive physical values.
    """
    specs = load_li2025_7d_prior()
    coordinates = _ordered_log10_vector(
        log10_values, specs, allow_outside_registered_prior=allow_outside_registered_prior
    )
    with np.errstate(over="ignore", invalid="ignore"):
        decoded = {
            spec.name: float(10.0**coordinate)
            for spec, coordinate in zip(specs, coordinates, strict=True)
        }
    physical = np.asarray(list(decoded.values()), dtype=float)
    if not np.isfinite(physical).all() or np.any(physical <= 0):
        raise Li2025SevenDParameterError(
            "decoded 7D physical values must be finite and positive"
        )
    return decoded


def sample_li2025_7d_log10(
    rng: np.random.Generator,
    sample_count: int = 1,
) -> np.ndarray:
    """Draw independent coordinates from the registered bounded triangular prior."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an explicit numpy.random.Generator")
    if isinstance(sample_count, bool) or not isinstance(sample_count, (int, np.integer)):
        raise TypeError("sample_count must be an integer")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    specs = load_li2025_7d_prior()
    samples = np.empty((int(sample_count), len(specs)), dtype=np.float64)
    for index, spec in enumerate(specs):
        samples[:, index] = rng.triangular(
            spec.lower, spec.mode, spec.upper, size=int(sample_count)
        )
    return samples


def li2025_7d_model_options() -> dict[str, Any]:
    """Return PyBaMM submodel options for the registered reactions.

    Li2025's external reservoir/mixing dry-out update is not a PyBaMM
    option and is not implemented by ``SEI porosity change`` alone.
    """
    return {
        "SEI": "interstitial-diffusion limited",
        "SEI on cracks": "true",
        "SEI porosity change": "true",
        "lithium plating": "partially reversible",
        "lithium plating porosity change": "true",
        "loss of active material": "stress-driven",
        "particle mechanics": ("swelling and cracking", "swelling only"),
        "thermal": "isothermal",
    }


def _negative_cracking_rate_function(rate: float):
    """Adapt the registered 25 °C scalar to PyBaMM's temperature-function interface.

    The registered source prior supplies one k_cr scalar and no activation energy
    for cracking. Keep the value constant over the supported 25 °C reference
    context; adding an Arrhenius slope here would invent an unregistered parameter.
    """
    def rate_at_temperature(_temperature_k):
        return rate

    rate_at_temperature.__name__ = "li2025_negative_cracking_rate"
    return rate_at_temperature


def _li2025_dead_lithium_decay_rate(sei_thickness):
    """Adapt gamma0 to PyBaMM's SEI-limited dead-lithium decay input.

    This is PyBaMM's O'Kane relation: gamma = gamma0 * L_sei,ref / L_sei.
    ``Initial SEI thickness [m]`` is that reference. It also supplies the
    assembled initial thickness, so replacing it with a later thickness changes
    the kinetics even when the seven log10 coefficients stay fixed. Continuation
    must keep the reference used when those coefficients were identified.
    """
    import pybamm

    gamma0 = pybamm.Parameter("Dead lithium decay constant [s-1]")
    initial_sei_thickness = pybamm.Parameter("Initial SEI thickness [m]")
    return gamma0 * initial_sei_thickness / sei_thickness


def _li2025_plating_exchange_current_density(
    electrolyte_concentration, _plated_lithium_concentration, _temperature
):
    """Map kLi to PyBaMM's plating exchange-current-density interface."""
    import pybamm

    k_li = pybamm.Parameter("Lithium plating kinetic rate constant [m.s-1]")
    return pybamm.constants.F * k_li * electrolyte_concentration


def _li2025_stripping_exchange_current_density(
    _electrolyte_concentration, plated_lithium_concentration, _temperature
):
    """Map kLi to PyBaMM's stripping exchange-current-density interface."""
    import pybamm

    k_li = pybamm.Parameter("Lithium plating kinetic rate constant [m.s-1]")
    return pybamm.constants.F * k_li * plated_lithium_concentration


def build_li2025_7d_parameter_updates(
    parameter_values: Any,
    log10_values: Sequence[float] | Mapping[str, float],
    *,
    source_audit_path: str | Path | None = None,
    allow_outside_registered_prior: bool = False,
) -> dict[str, Any]:
    """Build strict, existing-key-only PyBaMM updates for a 7D vector.

    Every prior coordinate and required functional mapping must resolve to
    parameter keys already present in ``parameter_values``. Optional fixed
    activation-energy aliases are set only when present; the MJ1 BOL-only
    parameter dictionary does not contain the ageing model's full
    fixed/mechanics parameter set and will fail here.
    """
    specs = load_li2025_7d_prior()
    coordinates = _ordered_log10_vector(
        log10_values, specs, allow_outside_registered_prior=allow_outside_registered_prior
    )
    physical = decode_li2025_7d(
        coordinates, allow_outside_registered_prior=allow_outside_registered_prior
    )
    available = set(parameter_values.keys())
    updates: dict[str, Any] = {}

    for spec in specs:
        matched_targets = [target for target in spec.targets if target in available]
        if not matched_targets:
            raise Li2025SevenDParameterError(
                f"no registered PyBaMM target is present for {spec.name}: {spec.targets}"
            )
        value: Any = physical[spec.name]
        if spec.name == "negative_cracking_rate_factor":
            value = _negative_cracking_rate_function(value)
        for target in matched_targets:
            updates[target] = value

    functional_updates = {
        "dead_lithium_decay_constant": {
            "Dead lithium decay rate [s-1]": _li2025_dead_lithium_decay_rate,
        },
        "plating_rate_constant": {
            "Exchange-current density for plating [A.m-2]": (
                _li2025_plating_exchange_current_density
            ),
            "Exchange-current density for stripping [A.m-2]": (
                _li2025_stripping_exchange_current_density
            ),
        },
    }
    for parameter_name, targets in functional_updates.items():
        missing_targets = sorted(set(targets) - available)
        if missing_targets:
            raise Li2025SevenDParameterError(
                f"required PyBaMM function targets for {parameter_name} are missing: "
                f"{missing_targets}"
            )
        updates.update(targets)

    if "Initial SEI thickness [m]" not in available:
        raise Li2025SevenDParameterError(
            "Li2025 dead-lithium decay mapping requires an existing "
            "Initial SEI thickness [m] reference value"
        )

    if "Ambient temperature [K]" not in available:
        raise Li2025SevenDParameterError(
            "7D MJ1 reference requires an existing Ambient temperature [K] key"
        )
    frozen_energies = _load_frozen_activation_energies(
        source_audit_path=source_audit_path
    )
    for fixed_name, aliases in FROZEN_PARAMETER_ALIASES.items():
        matches = [name for name in aliases if name in available]
        if fixed_name == "Ambient temperature [K]" and not matches:
            raise Li2025SevenDParameterError("ambient temperature parameter key is missing")
        if not matches:
            continue
        name = matches[0]
        if fixed_name in {
            "Ambient temperature [K]",
            "Initial temperature [K]",
            "Reference temperature [K]",
        }:
            updates[name] = REFERENCE_TEMPERATURE_K
        elif fixed_name == "SEI growth activation energy [J.mol-1]":
            updates[name] = frozen_energies[fixed_name]
        else:
            updates[name] = frozen_energies[
                "Negative electrode diffusivity activation energy [J.mol-1]"
            ]
    return updates


def apply_li2025_7d_parameters(
    parameter_values: Any,
    log10_values: Sequence[float] | Mapping[str, float],
    *,
    source_audit_path: str | Path | None = None,
    allow_outside_registered_prior: bool = False,
):
    """Return a copied parameter set with the seven values and fixed context applied."""
    updates = build_li2025_7d_parameter_updates(
        parameter_values,
        log10_values,
        source_audit_path=source_audit_path,
        allow_outside_registered_prior=allow_outside_registered_prior,
    )
    if isinstance(parameter_values, dict):
        updated = dict(parameter_values)
        updated.update(updates)
        return updated
    if not hasattr(parameter_values, "copy") or not hasattr(parameter_values, "update"):
        raise TypeError("parameter_values must be a dict or a copyable PyBaMM ParameterValues")
    updated = parameter_values.copy()
    updated.update(updates)
    return updated


def build_li2025_7d_dfn(
    parameter_values: Any,
    log10_values: Sequence[float] | Mapping[str, float],
    *,
    source_audit_path: str | Path | None = None,
    allow_outside_registered_prior: bool = False,
):
    """Build the degradation-enabled DFN structure and copied parameter values.

    The caller owns cell-specific OCP, geometry, initial state, and all fixed
    mechanical/plating parameters. The dead-lithium decay function uses the
    caller's existing ``Initial SEI thickness [m]`` as its reference value;
    this module does not infer the RPT100 ageing state. Every PyBaMM parameter
    key must be present before returning; key completeness does not establish
    scientifically qualified values, the external dry-out update, or a solved
    model.
    """
    import pybamm

    updated_values = apply_li2025_7d_parameters(
        parameter_values,
        log10_values,
        source_audit_path=source_audit_path,
        allow_outside_registered_prior=allow_outside_registered_prior,
    )
    model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options())
    canonical_values = (
        updated_values
        if isinstance(updated_values, pybamm.ParameterValues)
        else pybamm.ParameterValues(updated_values)
    )
    missing = sorted({str(parameter) for parameter in model.parameters} - set(canonical_values.keys()))
    if missing:
        raise Li2025SevenDParameterError(
            f"degradation DFN requires {len(missing)} additional parameter keys: {missing}"
        )
    return model, updated_values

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
