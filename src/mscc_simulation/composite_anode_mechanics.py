"""Development-only PCHIP volume-strain inputs for composite anodes.

The Gr–SiOx full-range curve is intentionally not registered until its nodes
are frozen by both project leads. The helpers here support synthetic tests and
explicitly supplied curves without implying material truth.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from numbers import Real
from types import MappingProxyType
from typing import Any, Callable, Literal

import numpy as np
import pybamm
from scipy.interpolate import PchipInterpolator


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_tuple(values: object, name: str) -> tuple[float, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be a one-dimensional numeric sequence")
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a one-dimensional numeric sequence") from exc
    if array.ndim != 1 or array.size < 2 or array.dtype.kind in "bOUSV":
        raise ValueError(f"{name} must contain at least two numeric values")
    result = tuple(_finite_real(value, f"{name}[{index}]") for index, value in enumerate(array))
    return result


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _validate_json_mapping_keys(value: Any) -> None:
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("provenance mapping keys must be strings")
        for item in value.values():
            _validate_json_mapping_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json_mapping_keys(item)


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class CompositeVolumeStrainSpec:
    """Immutable, explicit stoichiometry-to-volume-strain curve definition."""

    name: str
    sto_knots: tuple[float, ...]
    volume_strain_knots: tuple[float, ...]
    reference_sto: float = 0.0
    interpolator: Literal["pchip"] = "pchip"
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string")
        sto = _finite_tuple(self.sto_knots, "sto_knots")
        volume = _finite_tuple(self.volume_strain_knots, "volume_strain_knots")
        if len(sto) != len(volume):
            raise ValueError("sto_knots and volume_strain_knots must have equal lengths")
        if any(right <= left for left, right in zip(sto, sto[1:])):
            raise ValueError("sto_knots must be strictly increasing")
        if sto[0] > 0.0 or sto[-1] < 1.0:
            raise ValueError("sto_knots must cover [0.0, 1.0]")
        if any(value < 0.0 for value in volume) or any(
            right < left for left, right in zip(volume, volume[1:])
        ):
            raise ValueError("volume_strain_knots must be nonnegative and monotone nondecreasing")
        reference = _finite_real(self.reference_sto, "reference_sto")
        if not sto[0] <= reference <= sto[-1]:
            raise ValueError("reference_sto must lie within sto_knots")
        reference_value = float(PchipInterpolator(sto, volume)(reference))
        if not math.isclose(reference_value, 0.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("volume strain must be zero at reference_sto within 1e-12")
        if self.interpolator != "pchip":
            raise ValueError("interpolator must be 'pchip'")
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping")
        try:
            _validate_json_mapping_keys(self.provenance)
            provenance_json = json.loads(
                json.dumps(dict(self.provenance), allow_nan=False, sort_keys=True)
            )
        except (TypeError, ValueError) as exc:
            raise TypeError("provenance must contain only finite JSON-serializable values") from exc
        object.__setattr__(self, "sto_knots", sto)
        object.__setattr__(self, "volume_strain_knots", volume)
        object.__setattr__(self, "reference_sto", reference)
        object.__setattr__(self, "provenance", _freeze_json(provenance_json))

    def as_record(self) -> dict[str, Any]:
        """Return JSON-compatible curve metadata; no executable callable is included."""
        return {
            "name": self.name,
            "sto_knots": list(self.sto_knots),
            "volume_strain_knots": list(self.volume_strain_knots),
            "reference_sto": self.reference_sto,
            "interpolator": self.interpolator,
            "units": "dimensionless (dV/V0)",
            "provenance": _thaw_json(self.provenance),
            "assumption_boundaries": [
                "The supplied knots define an effective single-phase curve.",
                "A curve is not a parameter-truth claim or a registered material law.",
                "No extrapolation behavior is evidence-backed outside the supplied sto range.",
            ],
        }

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "CompositeVolumeStrainSpec":
        """Rebuild the typed specification from its serialized record."""
        if not isinstance(record, Mapping):
            raise TypeError("record must be a mapping")
        try:
            return cls(
                name=record["name"],
                sto_knots=record["sto_knots"],
                volume_strain_knots=record["volume_strain_knots"],
                reference_sto=record.get("reference_sto", 0.0),
                interpolator=record.get("interpolator", "pchip"),
                provenance=record.get("provenance", {}),
            )
        except KeyError as exc:
            raise ValueError(f"record is missing {exc.args[0]!r}") from exc


def build_pchip_volume_change_callable(
    spec: CompositeVolumeStrainSpec,
) -> Callable[[Any], Any]:
    """Build a numeric SciPy or symbolic PyBaMM PCHIP with an exact zero reference."""
    if not isinstance(spec, CompositeVolumeStrainSpec):
        raise TypeError("spec must be a CompositeVolumeStrainSpec")
    sto = np.asarray(spec.sto_knots, dtype=np.float64)
    volume = np.asarray(spec.volume_strain_knots, dtype=np.float64)
    numeric_interpolator = PchipInterpolator(sto, volume)

    def volume_change(sto_value: Any) -> Any:
        if isinstance(sto_value, pybamm.Symbol):
            interpolated = pybamm.Interpolant(
                sto,
                volume,
                sto_value,
                name=spec.name,
                interpolator="pchip",
            )
            reference = pybamm.Interpolant(
                sto,
                volume,
                pybamm.Scalar(spec.reference_sto),
                name=f"{spec.name} reference",
                interpolator="pchip",
            )
            return interpolated - reference
        return np.asarray(numeric_interpolator(sto_value)) - float(
            numeric_interpolator(spec.reference_sto)
        )

    volume_change.__name__ = spec.name
    return volume_change


def sturm_siox_volume_fraction(
    *,
    si_wt_frac: float = 0.035,
    oxygen_stoich_x: float = 1.0,
    inactive_wt_frac: float = 0.09,
    rho_gr_g_cm3: float = 2.26,
    rho_siox_g_cm3: float = 2.17,
) -> dict[str, Any]:
    """Convert Sturm's elemental-Si mass fraction to an assumed SiOx volume fraction."""
    si_fraction = _finite_real(si_wt_frac, "si_wt_frac")
    oxygen_x = _finite_real(oxygen_stoich_x, "oxygen_stoich_x")
    inactive_fraction = _finite_real(inactive_wt_frac, "inactive_wt_frac")
    rho_gr = _finite_real(rho_gr_g_cm3, "rho_gr_g_cm3")
    rho_siox = _finite_real(rho_siox_g_cm3, "rho_siox_g_cm3")
    if not 0.0 < si_fraction < 1.0:
        raise ValueError("si_wt_frac must be in (0, 1)")
    if oxygen_x < 0.0:
        raise ValueError("oxygen_stoich_x must be nonnegative")
    if not 0.0 <= inactive_fraction < 1.0:
        raise ValueError("inactive_wt_frac must be in [0, 1)")
    if rho_gr <= 0.0 or rho_siox <= 0.0:
        raise ValueError("active-material densities must be positive")

    m_si = 28.085
    m_o = 15.999
    w_ox = si_fraction * (1.0 + oxygen_x * m_o / m_si)
    w_gr = (1.0 - inactive_fraction) - w_ox
    if w_ox <= 0.0 or w_gr <= 0.0:
        raise ValueError("assumed SiOx and graphite active mass fractions must be positive")
    w_ox_active = w_ox / (w_ox + w_gr)
    f_ox = (w_ox / rho_siox) / (w_ox / rho_siox + w_gr / rho_gr)
    values = (w_ox, w_gr, w_ox_active, f_ox)
    if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in values):
        raise ValueError("derived mass and volume fractions must be finite and in (0, 1)")
    return {
        "si_wt_frac": si_fraction,
        "oxygen_stoich_x": oxygen_x,
        "inactive_wt_frac": inactive_fraction,
        "rho_gr_g_cm3": rho_gr,
        "rho_siox_g_cm3": rho_siox,
        "atomic_weights_g_mol": {"Si": m_si, "O": m_o},
        "w_ox": w_ox,
        "w_gr": w_gr,
        "w_ox_active": w_ox_active,
        "f_ox": f_ox,
        "formulas": {
            "w_ox": "si_wt_frac * (1 + oxygen_stoich_x * M_O / M_Si)",
            "w_gr": "(1 - inactive_wt_frac) - w_ox",
            "w_ox_active": "w_ox / (w_ox + w_gr)",
            "f_ox": "(w_ox / rho_siox) / (w_ox / rho_siox + w_gr / rho_gr)",
        },
        "provenance": {
            "sturm_2019": {
                "doi": "10.1016/j.jpowsour.2018.11.043",
                "section": "3.1",
                "reported": "MJ1 elemental Si approximately 3.5 wt%; assumed 9 wt% binder/conductive additive and 87.5 wt% graphite",
            },
            "garrick_2024": {
                "doi": "10.1149/1945-7111/ad7982",
                "table": "V",
                "densities_g_cm3": {"graphite": 2.26, "SiOx": 2.17},
                "mixing_rule": "active-material volume fractions from mass fractions divided by their densities",
            },
            "atomic_weights": {
                "source": "CIAAW standard atomic weights",
                "used_g_mol": {"Si": m_si, "O": m_o},
            },
            "explicit_assumptions": [
                "Elemental silicon is converted to SiOx using the explicitly supplied oxygen stoichiometry x.",
                "The non-inactive remainder closes only between SiOx and graphite.",
                "The default x=1 is an assumption, not a measured MJ1 oxide stoichiometry.",
                "This conversion is not a frozen volume-strain-versus-stoichiometry curve.",
            ],
            "parameter_truth_available": False,
            "verdict_emitted": False,
        },
    }


FROZEN_GR_SIOX_VOLUME_SPEC: CompositeVolumeStrainSpec | None = None


def gr_siox_volume_change_provenance() -> dict[str, Any]:
    """Report the evidence boundary while the full Gr–SiOx curve is pending."""
    return {
        "status": "pending_lead_curve_freeze",
        "frozen": False,
        "registered_mode_enabled": False,
        "material": "LG MJ1 NMC811 / Gr–SiOx",
        "composition_conversion": sturm_siox_volume_fraction(),
        "conversion_basis": [
            "Sturm et al. 2019 §3.1 reports approximately 3.5 wt% elemental Si for MJ1 and assumes 9 wt% binder/conductive additive.",
            "Garrick et al. 2024 Table V supplies graphite and SiOx densities and the active-material volume mixing rule.",
            "The default x=1 oxygen stoichiometry is an explicit conversion assumption.",
        ],
        "unresolved_evidence": [
            "Pegel et al. 2022 full parameter table has not been obtained; no full-domain nodes are registered.",
            "Willenberg et al. 2020 describes Samsung 35E, not LG MJ1, and is not treated as MJ1 full-domain evidence.",
            "Full-domain stoichiometry-to-volume-strain nodes require freeze by both project leads.",
        ],
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }


def gr_siox_volume_change(sto: Any) -> Any:
    """Evaluate a frozen Gr–SiOx curve or fail until lead-reviewed nodes exist."""
    spec = FROZEN_GR_SIOX_VOLUME_SPEC
    if spec is None:
        raise NotImplementedError(
            "Gr–SiOx volume change remains pending: both project leads must freeze the full-domain curve nodes first"
        )
    return build_pchip_volume_change_callable(spec)(sto)
