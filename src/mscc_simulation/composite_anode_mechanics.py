"""Development-only PCHIP volume-strain inputs for composite anodes.

The registered Gr–SiOx curve is a frozen literature-derived development
diagnostic. It does not claim parameter truth or exact reproduction of a cell
waveform.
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
from scipy.optimize import brentq
from scipy.special import expit


SILICON_ATOMIC_MASS_G_MOL = 28.085
OXYGEN_ATOMIC_MASS_G_MOL = 15.999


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

    m_si = SILICON_ATOMIC_MASS_G_MOL
    m_o = OXYGEN_ATOMIC_MASS_G_MOL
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


FROZEN_GR_SIOX_MODE_NAME = "gr_siox_garrick2024_sturm2019"

TEMPERATURE_K = 298.15
FARADAY_CONSTANT_C_MOL = 96485.33212
GAS_CONSTANT_J_MOL_K = 8.314462618
F_N_PER_VOLT = FARADAY_CONSTANT_C_MOL / (
    GAS_CONSTANT_J_MOL_K * TEMPERATURE_K
)
GRAPHITE_DEINTERCALATION_MSMR_PARAMETERS = (
    (0.2727415, 0.0913374, 4.8846456),
    (0.2178299, 0.0643502, 0.1006022),
    (0.1475209, 0.2256528, 0.7441439),
    (0.1306353, 0.2039881, 0.0550220),
    (0.0900853, 0.3187590, 0.0573700),
    (0.0880439, 0.0832304, 0.2420432),
)
SIOX_DEINTERCALATION_MSMR_PARAMETERS = (
    (0.728830, 0.219480, 4.568305),
    (0.446033, 0.419162, 2.890093),
    (0.458916, 0.062165, 0.517057),
    (0.267472, 0.150947, 1.190852),
)
GRAPHITE_STRAIN_MSMR_PARAMETERS = (
    (0.385158, 0.063436, 3.8968397, 0.15762789),
    (0.222804, 0.063140, 0.1118627, 0.20340128),
    (0.168886, 0.114316, 0.5709343, 0.16161513),
    (0.134704, 0.223136, 0.0596979, 0.04029462),
    (0.114554, 0.189927, 1.2259318, 0.10484699),
    (0.094173, 0.366044, 0.0636549, 0.10656544),
)
GRAPHITE_FIRST_DEINTERCALATION_CAPACITY_MAH_G = 358.0
SIOX_FIRST_DEINTERCALATION_CAPACITY_MAH_G = 1415.5
SIOX_VOLUME_STRAIN_PER_STOICHIOMETRY = 1.2
GRAPHITE_STRAIN_ROOT_LOWER_V = -2.0
GRAPHITE_STRAIN_ROOT_UPPER_V = 3.0
COMPOSITE_POTENTIAL_UPPER_V = 1.8
COMPOSITE_POTENTIAL_LOWER_V = 0.0
FROZEN_GR_SIOX_KNOT_COUNT = 201
FROZEN_GR_SIOX_ROOT_XTOL_V = 1e-14


def _msmr_site_stoichiometries(parameters: tuple[tuple[float, ...], ...], potential_v: float):
    return tuple(
        x_j
        * float(
            expit(
                (u0_v - potential_v)
                * F_N_PER_VOLT
                / omega_j
            )
        )
        for u0_v, x_j, omega_j, *_ in parameters
    )


def _msmr_phase_stoichiometry(
    parameters: tuple[tuple[float, ...], ...], potential_v: float
) -> float:
    return sum(_msmr_site_stoichiometries(parameters, potential_v))


def build_garrick2024_sturm2019_gr_siox_volume_spec() -> CompositeVolumeStrainSpec:
    """Build the frozen 201-node Gr–SiOx development curve from cited inputs."""
    composition = sturm_siox_volume_fraction()
    graphite_mass_fraction = float(composition["w_gr"])
    siox_mass_fraction = float(composition["w_ox"])
    graphite_capacity_weight = (
        graphite_mass_fraction * GRAPHITE_FIRST_DEINTERCALATION_CAPACITY_MAH_G
    )
    siox_capacity_weight = siox_mass_fraction * SIOX_FIRST_DEINTERCALATION_CAPACITY_MAH_G
    total_capacity_weight = graphite_capacity_weight + siox_capacity_weight
    siox_capacity_fraction = siox_capacity_weight / total_capacity_weight
    siox_volume_fraction = float(composition["f_ox"])

    def graphite_stoichiometry(potential_v: float) -> float:
        return _msmr_phase_stoichiometry(
            GRAPHITE_DEINTERCALATION_MSMR_PARAMETERS, potential_v
        )

    def siox_stoichiometry(potential_v: float) -> float:
        return _msmr_phase_stoichiometry(
            SIOX_DEINTERCALATION_MSMR_PARAMETERS, potential_v
        )

    def graphite_volume_strain(graphite_sto: float) -> float:
        potential_v = brentq(
            lambda value: _msmr_phase_stoichiometry(
                GRAPHITE_STRAIN_MSMR_PARAMETERS, value
            )
            - graphite_sto,
            GRAPHITE_STRAIN_ROOT_LOWER_V,
            GRAPHITE_STRAIN_ROOT_UPPER_V,
            xtol=FROZEN_GR_SIOX_ROOT_XTOL_V,
        )
        site_stoichiometries = _msmr_site_stoichiometries(
            GRAPHITE_STRAIN_MSMR_PARAMETERS, potential_v
        )
        return sum(
            parameters[3] * site_stoichiometry
            for parameters, site_stoichiometry in zip(
                GRAPHITE_STRAIN_MSMR_PARAMETERS, site_stoichiometries
            )
        )

    def capacity_weighted_stoichiometry(potential_v: float) -> float:
        return (
            graphite_capacity_weight * graphite_stoichiometry(potential_v)
            + siox_capacity_weight * siox_stoichiometry(potential_v)
        ) / total_capacity_weight

    lower_capacity = capacity_weighted_stoichiometry(COMPOSITE_POTENTIAL_UPPER_V)
    upper_capacity = capacity_weighted_stoichiometry(COMPOSITE_POTENTIAL_LOWER_V)

    def mixed_volume_strain(potential_v: float) -> float:
        return (
            (1.0 - siox_volume_fraction)
            * graphite_volume_strain(graphite_stoichiometry(potential_v))
            + siox_volume_fraction
            * SIOX_VOLUME_STRAIN_PER_STOICHIOMETRY
            * siox_stoichiometry(potential_v)
        )

    reference_volume_strain = mixed_volume_strain(COMPOSITE_POTENTIAL_UPPER_V)
    sto_knots = tuple(index / (FROZEN_GR_SIOX_KNOT_COUNT - 1) for index in range(FROZEN_GR_SIOX_KNOT_COUNT))
    volume_knots: list[float] = []
    for index, sto in enumerate(sto_knots):
        if index == 0:
            potential_v = COMPOSITE_POTENTIAL_UPPER_V
        elif index == FROZEN_GR_SIOX_KNOT_COUNT - 1:
            potential_v = COMPOSITE_POTENTIAL_LOWER_V
        else:
            target_capacity = lower_capacity + sto * (upper_capacity - lower_capacity)
            potential_v = brentq(
                lambda value: capacity_weighted_stoichiometry(value) - target_capacity,
                COMPOSITE_POTENTIAL_LOWER_V,
                COMPOSITE_POTENTIAL_UPPER_V,
                xtol=FROZEN_GR_SIOX_ROOT_XTOL_V,
            )
        volume_knots.append(
            (mixed_volume_strain(potential_v) - reference_volume_strain)
            / (1.0 + reference_volume_strain)
        )

    max_siox_stoichiometry = siox_stoichiometry(COMPOSITE_POTENTIAL_LOWER_V)
    return CompositeVolumeStrainSpec(
        name=FROZEN_GR_SIOX_MODE_NAME,
        sto_knots=sto_knots,
        volume_strain_knots=tuple(volume_knots),
        reference_sto=0.0,
        interpolator="pchip",
        provenance={
            "status": "frozen_development_diagnostic_curve",
            "frozen": True,
            "registered_mode_enabled": True,
            "mode_name": FROZEN_GR_SIOX_MODE_NAME,
            "composition_conversion": composition,
            "sources": {
                "sturm_2019": {
                    "doi": "10.1016/j.jpowsour.2018.11.043",
                    "section": "3.1",
                    "icp_oes_reported": {
                        "si_wt_frac": composition["si_wt_frac"],
                    },
                    "author_assumed": {
                        "inactive_wt_frac": composition["inactive_wt_frac"],
                    },
                },
                "project_assumptions": {
                    "oxygen_stoich_x": composition["oxygen_stoich_x"],
                    "note": "Elemental Si to SiOx conversion uses project-assumed x=1; active-material balance closes between graphite and SiO.",
                },
                "garrick_2024": {
                    "doi": "10.1149/1945-7111/ad7982",
                    "tables": {
                        "II": "graphite deintercalation MSMR parameters",
                        "IV": "SiOx deintercalation MSMR parameters",
                        "V": "graphite and SiOx densities",
                    },
                    "graphite_deintercalation_msmr_parameters": GRAPHITE_DEINTERCALATION_MSMR_PARAMETERS,
                    "siox_deintercalation_msmr_parameters": SIOX_DEINTERCALATION_MSMR_PARAMETERS,
                    "rho_gr_g_cm3": composition["rho_gr_g_cm3"],
                    "rho_siox_g_cm3": composition["rho_siox_g_cm3"],
                },
                "garrick_2023": {
                    "doi": "10.1149/1945-7111/acdf8b",
                    "table": "IV",
                    "equation": "34",
                    "graphite_strain_msmr_parameters": GRAPHITE_STRAIN_MSMR_PARAMETERS,
                },
                "qiao_2022": {
                    "doi": "10.13208/j.electrochem.210812",
                    "journal": "Journal of Electrochemistry",
                    "citation": "Qiao et al. 2022, Journal of Electrochemistry 28(5): 2108121",
                    "url": "https://electrochem.xmu.edu.cn/CN/10.13208/j.electrochem.210812",
                    "section": "2.1",
                    "reported_first_deintercalation_capacities_mAh_g": {
                        "graphite": GRAPHITE_FIRST_DEINTERCALATION_CAPACITY_MAH_G,
                        "siox": SIOX_FIRST_DEINTERCALATION_CAPACITY_MAH_G,
                    },
                    "role": "project transfer assumption for composite capacity weighting",
                },
                "schamel_2025": {
                    "doi": "10.1002/batt.202500147",
                    "section": "3.2.3",
                    "equation": "6",
                    "siox_volume_strain_closure": "v_SiOx = 1.2 * x_SiOx",
                },
            },
            "constants": {
                "temperature_k": TEMPERATURE_K,
                "faraday_constant_c_mol": FARADAY_CONSTANT_C_MOL,
                "gas_constant_j_mol_k": GAS_CONSTANT_J_MOL_K,
                "f_n_per_v": F_N_PER_VOLT,
            },
            "derived": {
                "mass_fractions_active_and_inactive": {
                    "w_gr": graphite_mass_fraction,
                    "w_siox": siox_mass_fraction,
                    "inactive_wt_frac": float(composition["inactive_wt_frac"]),
                },
                "volume_fraction_siox": siox_volume_fraction,
                "q_gr_capacity_weight": graphite_capacity_weight,
                "q_siox_capacity_weight": siox_capacity_weight,
                "q_siox_over_q_total": siox_capacity_fraction,
                "max_x_siox_at_0_v": max_siox_stoichiometry,
                "b_1_8_v": lower_capacity,
                "b_0_v": upper_capacity,
                "reference_volume_strain": reference_volume_strain,
            },
            "construction": {
                "phase_stoichiometry": "sum_j(X_j * expit((U0_j - U) * F / (R * T) / omega_j))",
                "graphite_strain_root_bracket_v": [
                    GRAPHITE_STRAIN_ROOT_LOWER_V,
                    GRAPHITE_STRAIN_ROOT_UPPER_V,
                ],
                "composite_stoichiometry_domain_v": [
                    COMPOSITE_POTENTIAL_LOWER_V,
                    COMPOSITE_POTENTIAL_UPPER_V,
                ],
                "root_xtol_v": FROZEN_GR_SIOX_ROOT_XTOL_V,
                "knot_count": FROZEN_GR_SIOX_KNOT_COUNT,
            },
            "explicit_boundaries": [
                "P2D electrode thickness uses v_eff(<theta>_R); surface tangential stress uses <v_eff(theta)>_R - v_eff(theta_s); surface displacement uses <v_eff(theta)>_R - v_eff(theta_init), which may differ from v_eff(<theta>_R) when radial gradients exist.",
                "Existing negative-electrode OCP, lithium-pool, and electrolyte/reservoir contracts are unchanged.",
                "The source tables and project transfer assumptions define a development diagnostic curve, not material truth.",
            ],
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "exact_waveform_match": False,
        },
    )


FROZEN_GR_SIOX_VOLUME_SPEC: CompositeVolumeStrainSpec = (
    build_garrick2024_sturm2019_gr_siox_volume_spec()
)


def gr_siox_volume_change_provenance() -> dict[str, Any]:
    """Report the frozen curve and its evidence boundaries."""
    return {
        "status": "frozen_development_diagnostic_curve",
        "frozen": True,
        "registered_mode_enabled": True,
        "mode_name": FROZEN_GR_SIOX_MODE_NAME,
        "provenance": FROZEN_GR_SIOX_VOLUME_SPEC.as_record()["provenance"],
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "exact_waveform_match": False,
    }


def gr_siox_volume_change(sto: Any) -> Any:
    """Evaluate the frozen Gr–SiOx curve for scalars, arrays, or PyBaMM symbols."""
    return build_pchip_volume_change_callable(FROZEN_GR_SIOX_VOLUME_SPEC)(sto)
