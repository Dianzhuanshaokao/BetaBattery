"""Explicit Li2025-to-MJ1 fixed-parameter candidate for conditional 7D work.

The generic builder starts from one verified cell/RPT 11D draw (usually an SBI
posterior mean; no parameter truth). It requires callers to provide the
unknown degradation and reservoir states, and an explicit 7D vector. Table values are transfer hypotheses, not
MJ1 truth. It returns PyBaMM 26.4.3 ParameterValues together with provenance
and missing-key diagnostics; it does not solve a model or propagate the RPT
state to cycle 101.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_11D_CONFIG_PATH = PROJECT_ROOT / "configs" / "sbi_0p1c_prior.json"
DEFAULT_TRANSFER_AUDIT_PATH = (
    PROJECT_ROOT / "results" / "7D" / "degradation_priors" / "joule_mj1_7d_transfer_audit.json"
)
DEFAULT_SOURCE_AUDIT_PATH = (
    PROJECT_ROOT / "results" / "7D" / "degradation_priors" / "li2025_7d_source_audit.json"
)

RPT100_PARAMETER_SEMANTICS = "current_RPT_effective_parameters_not_BOL"
_ALLOWED_STATE_STATUS = frozenset(
    {"measured_MJ1", "replayed_from_MJ1_history", "profile_candidate", "transfer_hypothesis"}
)
_ALLOWED_FUNCTION_STATUS = frozenset(
    {"measured_MJ1", "replayed_from_MJ1_history", "source_transfer_hypothesis", "profile_candidate"}
)
_ALLOWED_7D_ROLE = frozenset(
    {
        "feasibility_seed",
        "explicit_prior_draw",
        "posterior_validation_draw",
        "interval_posterior_mean",
        "same_interval_fit_posterior_draw",
        "holdout_frozen_prediction_draw",
        "track_a_sei2d_posterior_mean",
        "track_a_posterior_draw",
        "native_checkpoint_preserved",
    }
)

_EXPECTED_11D_NAMES = (
    "D_s_n",
    "D_s_p",
    "k_n",
    "k_p",
    "D_e",
    "sigma_e",
    "R_f",
    "eps_s_n",
    "eps_s_p",
    "theta_n_init",
    "theta_p_init",
)
_DRAW_TO_PARAMETER = {
    "eps_s_n": ("Negative electrode active material volume fraction",),
    "eps_s_p": ("Positive electrode active material volume fraction",),
    "theta_n_init": ("Initial concentration in negative electrode [mol.m-3]",),
    "theta_p_init": ("Initial concentration in positive electrode [mol.m-3]",),
    "R_f": ("SEI resistivity [Ohm.m]",),
    "D_s_n": ("Negative electrode diffusivity [m2.s-1]",),
    "D_s_p": ("Positive electrode diffusivity [m2.s-1]",),
    "k_n": ("Negative electrode exchange-current density [A.m-2]",),
    "k_p": ("Positive electrode exchange-current density [A.m-2]",),
    "D_e": ("Electrolyte diffusivity [m2.s-1]",),
    "sigma_e": ("Electrolyte conductivity [S.m-1]",),
}
_ENDPOINT_PRIOR_TO_SHORT = {
    "D_s_n [m2/s]": "D_s_n",
    "D_s_p [m2/s]": "D_s_p",
    "k_n [(A/m2)(mol/m3)^(-1.5)]": "k_n",
    "k_p [(A/m2)(mol/m3)^(-1.5)]": "k_p",
    "D_e": "D_e",
    "sigma_e": "sigma_e",
    "R_f [ohm*m^2]": "R_f",
    "eps_s_n": "eps_s_n",
    "eps_s_p": "eps_s_p",
    "theta_n_init": "theta_n_init",
    "theta_p_init": "theta_p_init",
}
_EXPECTED_11D_CONFIG_NAMES = (
    "D_s_n [m2/s]",
    "D_s_p [m2/s]",
    "k_n [(A/m2)(mol/m3)^(-1.5)]",
    "k_p [(A/m2)(mol/m3)^(-1.5)]",
    "D_e",
    "sigma_e",
    "R_f [ohm*m^2]",
    "eps_s_n",
    "eps_s_p",
    "theta_n_init",
    "theta_p_init",
)

_RPT100_STATE_VALUE_FIELDS = (
    "initial_inner_sei_thickness_m",
    "initial_outer_sei_thickness_m",
    "initial_sei_on_cracks_thickness_m",
    "initial_plated_lithium_concentration_mol_m3",
    "initial_dead_lithium_concentration_mol_m3",
    "initial_electrolyte_concentration_mol_m3",
    "negative_crack_length_m",
    "negative_crack_width_m",
    "negative_crack_density_per_m2",
)

_RESERVOIR_STATE_VALUE_FIELDS = (
    "jelly_roll_electrolyte_volume_m3",
    "jelly_roll_lithium_mol",
    "jelly_roll_ec_mol",
    "external_reservoir_volume_m3",
    "external_reservoir_lithium_mol",
    "external_reservoir_ec_mol",
    "effective_wetted_fraction",
)

_GEOMETRY_AND_OCV_KEYS = (
    "Electrode height [m]",
    "Electrode width [m]",
    "Negative electrode thickness [m]",
    "Positive electrode thickness [m]",
    "Separator thickness [m]",
    "Negative electrode porosity",
    "Positive electrode porosity",
    "Separator porosity",
    "Negative particle radius [m]",
    "Positive particle radius [m]",
    "Negative electrode OCP [V]",
    "Positive electrode OCP [V]",
    "Maximum concentration in negative electrode [mol.m-3]",
    "Maximum concentration in positive electrode [mol.m-3]",
)


class JouleMJ17DFixedParameterError(ValueError):
    """Raised when a fixed-parameter candidate violates its explicit contract."""


@dataclass(frozen=True)
class CellRPT11DDraw:
    """One 11D effective-parameter draw at an arbitrary cell/RPT checkpoint.

    The draw is a conditional SBI summary, not a parameter truth.  The
    generic class deliberately does not require cell 1, RPT100, draw 942 or a
    D/D_1.csv source; those checks belong to the legacy cell-1 adapter below.
    """

    draw_index: int
    draw_count: int
    parameter_names: tuple[str, ...]
    physical_values: tuple[float, ...]
    cell_id: int
    rpt_cycle: int
    parameter_semantics: str
    source_member: str
    posterior_sha256: str | None
    observation_sha256: str | None
    training_manifest_sha256: str | None

    def __post_init__(self) -> None:
        if isinstance(self.draw_index, bool) or not isinstance(self.draw_index, Integral):
            raise JouleMJ17DFixedParameterError("draw_index must be an integer")
        if self.draw_index < 0:
            raise JouleMJ17DFixedParameterError("draw_index must be nonnegative")
        if isinstance(self.draw_count, bool) or not isinstance(self.draw_count, Integral):
            raise JouleMJ17DFixedParameterError("draw_count must be an integer")
        if self.draw_count <= 0 or self.draw_index >= self.draw_count:
            raise JouleMJ17DFixedParameterError("draw_index must identify one available posterior draw")
        if isinstance(self.cell_id, bool) or not isinstance(self.cell_id, Integral) or self.cell_id <= 0:
            raise JouleMJ17DFixedParameterError("cell_id must be a positive integer")
        if isinstance(self.rpt_cycle, bool) or not isinstance(self.rpt_cycle, Integral) or int(self.rpt_cycle) < 0:
            raise JouleMJ17DFixedParameterError("rpt_cycle must be a non-negative integer")
        if self.parameter_semantics != RPT100_PARAMETER_SEMANTICS:
            raise JouleMJ17DFixedParameterError("the 11D draw must be an RPT-effective snapshot")
        if self.parameter_names != _EXPECTED_11D_NAMES or len(self.physical_values) != 11:
            raise JouleMJ17DFixedParameterError("the 11D draw names/order/shape are invalid")
        if not np.isfinite(np.asarray(self.physical_values, dtype=float)).all():
            raise JouleMJ17DFixedParameterError("the 11D draw must contain only finite values")
        if not self.source_member:
            raise JouleMJ17DFixedParameterError("the 11D source_member is required")

    @property
    def values_by_name(self) -> dict[str, float]:
        return dict(zip(self.parameter_names, self.physical_values, strict=True))


class Cell1RPT10011DDraw(CellRPT11DDraw):
    """Legacy strict view for the registered cell-1 / RPT100 draw-942 path."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.cell_id != 1 or self.rpt_cycle != 100:
            raise JouleMJ17DFixedParameterError("the legacy 11D draw must identify cell 1 / RPT100")
        if self.source_member != "D/D_1.csv":
            raise JouleMJ17DFixedParameterError("cell-1 RPT100 source member must be D/D_1.csv")

@dataclass(frozen=True)
class RPT100MechanisticInitialState:
    """Caller-supplied hidden degradation state at the RPT100 discharge start.

    The 11D theta values describe the electrochemical start of the RPT100
    discharge. This object adds the unobserved ageing state at that same point;
    it is not filled from M50 initial conditions or from the 11D R_f value.
    """

    initial_inner_sei_thickness_m: float
    initial_outer_sei_thickness_m: float
    initial_sei_on_cracks_thickness_m: float
    initial_plated_lithium_concentration_mol_m3: float
    initial_dead_lithium_concentration_mol_m3: float
    initial_electrolyte_concentration_mol_m3: float
    negative_crack_length_m: float
    negative_crack_width_m: float
    negative_crack_density_per_m2: float
    source_status: str
    field_provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        for name in _RPT100_STATE_VALUE_FIELDS:
            value = _finite_real(getattr(self, name), name)
            if name in {
                "negative_crack_length_m",
                "negative_crack_width_m",
                "negative_crack_density_per_m2",
            }:
                if value <= 0:
                    raise JouleMJ17DFixedParameterError(f"{name} must be positive")
            elif value < 0:
                raise JouleMJ17DFixedParameterError(f"{name} must be nonnegative")
        if self.initial_inner_sei_thickness_m + self.initial_outer_sei_thickness_m <= 0:
            raise JouleMJ17DFixedParameterError("initial planar SEI thickness must be positive")
        if self.initial_electrolyte_concentration_mol_m3 <= 0:
            raise JouleMJ17DFixedParameterError(
                "initial_electrolyte_concentration_mol_m3 must be positive"
            )
        if self.source_status not in _ALLOWED_STATE_STATUS:
            raise JouleMJ17DFixedParameterError(
                f"source_status must be one of {sorted(_ALLOWED_STATE_STATUS)}"
            )
        _require_field_provenance(self.field_provenance, _RPT100_STATE_VALUE_FIELDS)


@dataclass(frozen=True)
class RPT100ReservoirState:
    """Explicit liquid/EC reservoir amounts and effective wetting state."""

    jelly_roll_electrolyte_volume_m3: float
    jelly_roll_lithium_mol: float
    jelly_roll_ec_mol: float
    external_reservoir_volume_m3: float
    external_reservoir_lithium_mol: float
    external_reservoir_ec_mol: float
    effective_wetted_fraction: float
    source_status: str
    field_provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        if _finite_real(self.jelly_roll_electrolyte_volume_m3, "jelly_roll_electrolyte_volume_m3") <= 0:
            raise JouleMJ17DFixedParameterError("jelly_roll_electrolyte_volume_m3 must be positive")
        external_volume = _finite_real(
            self.external_reservoir_volume_m3, "external_reservoir_volume_m3"
        )
        if external_volume < 0:
            raise JouleMJ17DFixedParameterError("external_reservoir_volume_m3 must be nonnegative")
        for name in (
            "jelly_roll_lithium_mol",
            "jelly_roll_ec_mol",
            "external_reservoir_lithium_mol",
            "external_reservoir_ec_mol",
        ):
            if _finite_real(getattr(self, name), name) < 0:
                raise JouleMJ17DFixedParameterError(f"{name} must be nonnegative")
        wetted = _finite_real(self.effective_wetted_fraction, "effective_wetted_fraction")
        if not 0 < wetted <= 1:
            raise JouleMJ17DFixedParameterError("effective_wetted_fraction must be in (0, 1]")
        if external_volume == 0 and (
            self.external_reservoir_lithium_mol != 0 or self.external_reservoir_ec_mol != 0
        ):
            raise JouleMJ17DFixedParameterError(
                "a zero-volume external reservoir must have zero Li and EC amounts"
            )
        if self.source_status not in _ALLOWED_STATE_STATUS:
            raise JouleMJ17DFixedParameterError(
                f"source_status must be one of {sorted(_ALLOWED_STATE_STATUS)}"
            )
        _require_field_provenance(self.field_provenance, _RESERVOIR_STATE_VALUE_FIELDS)

    @property
    def derived_concentrations_mol_m3(self) -> dict[str, float | None]:
        return {
            "jelly_roll_lithium_concentration_mol_m3": (
                self.jelly_roll_lithium_mol / self.jelly_roll_electrolyte_volume_m3
            ),
            "jelly_roll_ec_concentration_mol_m3": (
                self.jelly_roll_ec_mol / self.jelly_roll_electrolyte_volume_m3
            ),
            "external_reservoir_lithium_concentration_mol_m3": (
                self.external_reservoir_lithium_mol / self.external_reservoir_volume_m3
                if self.external_reservoir_volume_m3 > 0
                else None
            ),
            "external_reservoir_ec_concentration_mol_m3": (
                self.external_reservoir_ec_mol / self.external_reservoir_volume_m3
                if self.external_reservoir_volume_m3 > 0
                else None
            ),
        }


@dataclass(frozen=True)
class PyBaMMFunctionHypothesis:
    """A caller-supplied function with explicit source and transfer status."""

    function: Callable[..., Any]
    source_reference: str
    status: str
    rationale: str

    def __post_init__(self) -> None:
        if not callable(self.function):
            raise JouleMJ17DFixedParameterError("function override must be callable")
        if self.status not in _ALLOWED_FUNCTION_STATUS:
            raise JouleMJ17DFixedParameterError(
                f"function status must be one of {sorted(_ALLOWED_FUNCTION_STATUS)}"
            )
        if not self.source_reference.strip() or not self.rationale.strip():
            raise JouleMJ17DFixedParameterError(
                "function overrides require a source_reference and rationale"
            )


@dataclass(frozen=True)
class ParameterValueProvenance:
    source: str
    status: str
    note: str
    eleven_d_parameter: str | None = None
    seven_d_parameter: str | None = None
    log10_value: float | None = None
    physical_value: float | None = None


@dataclass(frozen=True)
class JouleMJ17DFixedParameterCandidate:
    """ParameterValues and conditions needed by the next workflow layer."""

    parameter_values: Any
    parameter_provenance: Mapping[str, ParameterValueProvenance]
    state_provenance: Mapping[str, str]
    missing_model_keys: tuple[str, ...]
    audited_missing_keys: tuple[str, ...]
    model_keys_verified: bool
    seven_d_log10_values: tuple[float, ...]
    seven_d_values: Mapping[str, float]
    seven_d_role: str
    draw_index: int
    rpt100_conditioning_state: Mapping[str, Any]
    reservoir_state: RPT100ReservoirState
    warnings: tuple[str, ...]
    pybamm_version: str
    dead_lithium_model_initial_condition_applied: bool = False
    model_ready: bool = False

    @property
    def parameter_keys_complete_for_audited_dfn(self) -> bool:
        return self.model_keys_verified and not self.missing_model_keys

    @property
    def cycle101_m_start_solution_ready(self) -> bool:
        return False

    @property
    def full_ageing_workflow_ready(self) -> bool:
        """The candidate does not replace PyBaMM's zero dead-Li initial condition or run dry-out."""
        return False



def load_cell_rpt_11d_draw(
    project_root: str | Path,
    cell_id: int,
    rpt_cycle: int,
    *,
    summary_path: str | Path | None = None,
    records_path: str | Path | None = None,
) -> CellRPT11DDraw:
    """Build a generic SBI 11D draw for any cell/RPT from the closed-loop mean.

    The closed-loop posterior summary stores the mean in sampling coordinates.
    This helper converts log10 coordinates back to physical values.  It is a
    point summary, not a posterior sample; callers must record that limitation.
    """
    import csv

    root = Path(project_root)
    records_file = Path(records_path or root / "data/LG_MJ1/observations/records.csv")
    summary_file = Path(summary_path or root / "results/11D/closed_loop/posterior_summary.npz")
    records = sorted(
        (
            row for row in csv.DictReader(records_file.open(newline=""))
            if row["status"] == "encoded_not_inferred"
        ),
        key=lambda row: (int(row["cell_id"]), int(row["nominal_checkpoint_cycles"])),
    )
    with np.load(summary_file, allow_pickle=False) as summary:
        indices = np.asarray(summary["index"], dtype=np.int64)
        means = np.asarray(summary["posterior_mean"], dtype=np.float64)
    if len(records) != means.shape[0] or indices.shape != (means.shape[0],):
        raise JouleMJ17DFixedParameterError("11D posterior summary does not match records")
    matches = [
        position for position, record in enumerate(records)
        if int(record["cell_id"]) == int(cell_id)
        and int(record["nominal_checkpoint_cycles"]) == int(rpt_cycle)
    ]
    if len(matches) != 1:
        raise JouleMJ17DFixedParameterError(
            f"expected one encoded 11D record for cell {cell_id} / RPT{rpt_cycle}"
        )
    record = records[matches[0]]
    row = int(np.where(indices == matches[0])[0][0]) if np.any(indices == matches[0]) else None
    if row is None:
        raise JouleMJ17DFixedParameterError("11D summary has no row for the requested record")
    config = json.loads(DEFAULT_11D_CONFIG_PATH.read_text(encoding="utf-8"))
    parameters = config["prior"]["parameters"]
    if tuple(item["name"] for item in parameters) != _EXPECTED_11D_CONFIG_NAMES:
        raise JouleMJ17DFixedParameterError("11D prior names/order changed")
    physical = []
    for item, coordinate in zip(parameters, means[row], strict=True):
        value = float(coordinate)
        if item["log10"]:
            value = 10.0 ** value
        physical.append(value)
    return CellRPT11DDraw(
        draw_index=0,
        draw_count=1,
        parameter_names=_EXPECTED_11D_NAMES,
        physical_values=tuple(physical),
        cell_id=int(cell_id),
        rpt_cycle=int(rpt_cycle),
        parameter_semantics=RPT100_PARAMETER_SEMANTICS,
        source_member=str(record["source_member"]),
        posterior_sha256=None,
        observation_sha256=None,
        training_manifest_sha256=None,
    )


def select_cell_1_100_cycle_11d_draw(
    verified_bundle: Mapping[str, Any], draw_index: int
) -> Cell1RPT10011DDraw:
    """Select exactly one joint draw from ``load_cell_1_100_cycle_11d_input`` output."""
    if isinstance(draw_index, bool) or not isinstance(draw_index, Integral):
        raise JouleMJ17DFixedParameterError("draw_index must be an integer")
    if draw_index < 0:
        raise JouleMJ17DFixedParameterError("draw_index must be nonnegative")
    if not isinstance(verified_bundle, Mapping):
        raise JouleMJ17DFixedParameterError("verified_bundle must be a mapping")
    identity = (
        verified_bundle.get("cell_id"),
        verified_bundle.get("rpt_cycle"),
        verified_bundle.get("parameter_semantics"),
    )
    if identity != (1, 100, RPT100_PARAMETER_SEMANTICS):
        raise JouleMJ17DFixedParameterError(
            "bundle must be the verified cell 1 / RPT100 effective-parameter bundle"
        )
    names = tuple(verified_bundle.get("parameter_names", ()))
    if names != _EXPECTED_11D_NAMES:
        raise JouleMJ17DFixedParameterError("bundle has an unexpected 11D parameter order")
    raw_draws = verified_bundle.get("physical_parameter_draws")
    if not isinstance(raw_draws, np.ndarray) or raw_draws.dtype.kind not in "fiu":
        raise JouleMJ17DFixedParameterError("bundle physical draws must be the verified numeric ndarray")
    draws = np.asarray(raw_draws, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != 11 or draw_index >= draws.shape[0]:
        raise JouleMJ17DFixedParameterError("draw index/physical draw matrix shape is invalid")
    if not np.isfinite(draws[draw_index]).all():
        raise JouleMJ17DFixedParameterError("selected 11D joint draw is nonfinite")
    _validate_11d_physical_draw(tuple(float(value) for value in draws[draw_index]))
    return Cell1RPT10011DDraw(
        draw_index=int(draw_index),
        draw_count=int(draws.shape[0]),
        parameter_names=names,
        physical_values=tuple(float(value) for value in draws[draw_index]),
        cell_id=1,
        rpt_cycle=100,
        parameter_semantics=RPT100_PARAMETER_SEMANTICS,
        source_member=str(verified_bundle.get("source_member", "")),
        posterior_sha256=str(verified_bundle.get("posterior_sha256", "")),
        observation_sha256=str(verified_bundle.get("observation_sha256", "")),
        training_manifest_sha256=str(verified_bundle.get("training_manifest_sha256", "")),
    )


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise JouleMJ17DFixedParameterError(f"cannot load {label}: {exc}") from exc
    if not isinstance(result, dict):
        raise JouleMJ17DFixedParameterError(f"{label} must be a JSON object")
    return result


def _load_source_audit_context(path: str | Path = DEFAULT_SOURCE_AUDIT_PATH) -> dict[str, Any]:
    return _load_json(Path(path), "Li2025 7D source audit")["frozen_25c_context"]


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return value == value.lower()


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise JouleMJ17DFixedParameterError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value):
        raise JouleMJ17DFixedParameterError(f"{name} must be a finite real number")
    return value


def _require_field_provenance(provenance: Mapping[str, str], fields: Sequence[str]) -> None:
    if not isinstance(provenance, Mapping):
        raise JouleMJ17DFixedParameterError("field_provenance must be a mapping")
    missing = sorted(set(fields) - set(provenance))
    extra = sorted(set(provenance) - set(fields))
    if missing or extra:
        raise JouleMJ17DFixedParameterError(
            f"field_provenance keys must match explicit state fields; missing={missing}, extra={extra}"
        )
    if any(not isinstance(provenance[name], str) or not provenance[name].strip() for name in fields):
        raise JouleMJ17DFixedParameterError("each explicit state field needs a provenance string")


def _load_seven_d_vector(
    values: Sequence[float] | Mapping[str, float], role: str
) -> tuple[np.ndarray, dict[str, float], tuple[Any, ...]]:
    from identification_7d.prior import (
        PARAMETER_ORDER,
        Li2025SevenDParameterError,
        decode_li2025_7d,
        load_li2025_7d_prior,
    )

    if role not in _ALLOWED_7D_ROLE:
        raise JouleMJ17DFixedParameterError(
            f"seven_d_role must be one of {sorted(_ALLOWED_7D_ROLE)}"
        )
    if isinstance(values, Mapping):
        if set(values) != set(PARAMETER_ORDER):
            raise JouleMJ17DFixedParameterError("named 7D vector must match the registered names")
        vector = np.asarray([_finite_real(values[name], name) for name in PARAMETER_ORDER])
    else:
        try:
            vector = np.asarray([_finite_real(value, f"7D coordinate {i}")
                                 for i, value in enumerate(values)])
        except TypeError as exc:
            raise JouleMJ17DFixedParameterError("seven_d_log10_values must be a sequence") from exc
    specs = load_li2025_7d_prior()
    if vector.shape != (7,) or not np.isfinite(vector).all():
        raise JouleMJ17DFixedParameterError("an explicit finite seven-coordinate log10 vector is required")
    # ``decode_li2025_7d`` owns the registered-support check: strict by
    # default, and permissive only inside an explicit outside-prior
    # diagnostic scope entered by a labelled probe entry point.
    try:
        decoded = decode_li2025_7d(vector)
    except Li2025SevenDParameterError as exc:
        raise JouleMJ17DFixedParameterError(str(exc)) from exc
    return vector, decoded, specs


def _positive_volume_change_candidate(sto: Any) -> Any:
    """PyBaMM 26.4.3 OKane2022 linear NMC volume-change transfer hypothesis."""
    import pybamm

    omega = pybamm.Parameter("Positive electrode partial molar volume [m3.mol-1]")
    c_s_max = pybamm.Parameter("Maximum concentration in positive electrode [mol.m-3]")
    return omega * c_s_max * sto


def _validate_function_hypothesis(
    key: str,
    hypothesis: PyBaMMFunctionHypothesis,
    pybamm: Any,
) -> None:
    positional_count = 1 if key in {
        "Negative electrode volume change",
        "Positive electrode volume change",
    } else 0
    try:
        signature = inspect.signature(hypothesis.function)
        signature.bind(*([pybamm.Scalar(0.5)] * positional_count))
        output = hypothesis.function(*([pybamm.Scalar(0.5)] * positional_count))
    except (TypeError, ValueError) as exc:
        raise JouleMJ17DFixedParameterError(
            f"{key} must accept {positional_count} PyBaMM positional argument(s)"
        ) from exc
    if output is None or isinstance(output, bool):
        raise JouleMJ17DFixedParameterError(f"{key} returned an invalid value")
    if isinstance(output, Real) and not math.isfinite(float(output)):
        raise JouleMJ17DFixedParameterError(f"{key} returned a nonfinite number")
    if not isinstance(output, (Real, pybamm.Symbol)):
        raise JouleMJ17DFixedParameterError(
            f"{key} must return a finite scalar or PyBaMM Symbol, got {type(output).__name__}"
        )


_TABLE_VALUE_PATHS = {
    "Cell thermal expansion coefficient [m.K-1]": ("table_6_mechanics", "cell_thermal_expansion_coefficient_m_k"),
    "Lithium interstitial reference concentration [mol.m-3]": ("table_8_negative_sei_and_electrolyte", "lithium_interstitial_reference_concentration_mol_m3"),
    "Lithium metal partial molar volume [m3.mol-1]": ("table_8_negative_sei_and_electrolyte", "lithium_metal_partial_molar_volume_m3_mol"),
    "Lithium plating transfer coefficient": ("table_8_negative_sei_and_electrolyte", "lithium_plating_transfer_coefficient"),
    "Negative electrode LAM constant exponential term": ("table_9_lam_and_cracking", "lam_exponential_term_positive_and_negative"),
    "Negative electrode Paris' law constant b": ("table_9_lam_and_cracking", "paris_law_b_positive_and_negative"),
    "Negative electrode Paris' law constant m": ("table_9_lam_and_cracking", "paris_law_m_positive_and_negative"),
    "Negative electrode Poisson's ratio": ("table_6_mechanics", "poisson_ratio_negative"),
    "Negative electrode Young's modulus [Pa]": ("table_6_mechanics", "young_modulus_pa_negative"),
    "Negative electrode critical stress [Pa]": ("table_9_lam_and_cracking", "critical_stress_pa_negative"),
    "Negative electrode partial molar volume [m3.mol-1]": ("table_6_mechanics", "partial_molar_volume_m3_mol_negative"),
    "Negative electrode reference concentration for free of deformation [mol.m-3]": ("table_6_mechanics", "reference_concentration_mol_m3_positive_and_negative"),
    "Positive electrode LAM constant exponential term": ("table_9_lam_and_cracking", "lam_exponential_term_positive_and_negative"),
    "Positive electrode Poisson's ratio": ("table_6_mechanics", "poisson_ratio_positive"),
    "Positive electrode Young's modulus [Pa]": ("table_6_mechanics", "young_modulus_pa_positive"),
    "Positive electrode critical stress [Pa]": ("table_9_lam_and_cracking", "critical_stress_pa_positive"),
    "Positive electrode partial molar volume [m3.mol-1]": ("table_6_mechanics", "partial_molar_volume_m3_mol_positive"),
    "Positive electrode reference concentration for free of deformation [mol.m-3]": ("table_6_mechanics", "reference_concentration_mol_m3_positive_and_negative"),
}


def _table_value_map(audit: Mapping[str, Any]) -> dict[str, tuple[Any, str, str]]:
    fixed = audit["li2025_reference_fixed_values"]
    rows = {row["parameter"]: row for row in audit["missing_parameter_transfer_matrix"]}
    result = {}
    for key, (section, field) in _TABLE_VALUE_PATHS.items():
        row = rows[key]
        result[key] = (
            fixed[section][field],
            row["source"],
            row["mj1_transferability"] + " " + row["required_mapping"],
        )
    return result


def build_joule_mj1_7d_fixed_parameter_candidate(
    *,
    eleven_d_draw: CellRPT11DDraw,
    mechanistic_state: RPT100MechanisticInitialState,
    reservoir_state: RPT100ReservoirState,
    seven_d_log10_values: Sequence[float] | Mapping[str, float],
    seven_d_role: str,
    plating_state_scale_mol_m3: float = 1000.0,
    function_overrides: Mapping[str, PyBaMMFunctionHypothesis] | None = None,
    transfer_audit_path: str | Path = DEFAULT_TRANSFER_AUDIT_PATH,
    source_audit_path: str | Path = DEFAULT_SOURCE_AUDIT_PATH,
) -> JouleMJ17DFixedParameterCandidate:
    """Build ParameterValues and report actual PyBaMM parameter-key gaps.

    The input draw and unknown states are at the start of the complete RPT100
    discharge. A cycle-101 M starting solution must come from the later RPT
    continuation; this builder does not reuse the 11D theta values for M.
    """
    from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
    from identification_7d.prior import (
        PARAMETER_ORDER,
        apply_li2025_7d_parameters,
        li2025_7d_model_options,
        load_li2025_7d_prior,
    )

    if not isinstance(eleven_d_draw, CellRPT11DDraw):
        raise JouleMJ17DFixedParameterError("one selected cell/RPT 11D draw is required")
    if not isinstance(mechanistic_state, RPT100MechanisticInitialState):
        raise JouleMJ17DFixedParameterError("explicit RPT100 mechanistic state is required")
    if not isinstance(reservoir_state, RPT100ReservoirState):
        raise JouleMJ17DFixedParameterError("explicit RPT100 reservoir state is required")
    if eleven_d_draw.parameter_names != _EXPECTED_11D_NAMES:
        raise JouleMJ17DFixedParameterError("11D parameter order differs from the loader contract")
    _validate_11d_physical_draw(eleven_d_draw.physical_values)

    pybamm_version = _require_pybamm_26_4_3()
    pybamm = _pybamm_module()
    audit = _load_json(Path(transfer_audit_path), "Joule MJ1 transfer audit")
    audited_keys = tuple(audit["pybamm_key_gap"]["missing_keys"])
    if len(audited_keys) != 33 or len(set(audited_keys)) != 33:
        raise JouleMJ17DFixedParameterError("transfer audit must list 33 unique missing keys")
    vector, physical_7d, specs = _load_seven_d_vector(seven_d_log10_values, seven_d_role)
    draw = eleven_d_draw.values_by_name

    # Positional order is explicit because get_base_params_mj1 consumes a vector.
    base_order = ("D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
                  "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init")
    if base_order != _EXPECTED_11D_NAMES:
        raise JouleMJ17DFixedParameterError("11D loader order no longer matches the MJ1 base")
    parameters = get_base_params_mj1([draw[name] for name in base_order])
    frozen_keys = {key: parameters[key] for key in _GEOMETRY_AND_OCV_KEYS}
    provenance: dict[str, ParameterValueProvenance] = {
        key: ParameterValueProvenance(
            "configs/cell_specs/lg_mj1_spec.py::get_base_params_mj1",
            "frozen_MJ1_base",
            "Registered cell geometry/OCP; not overridden by this builder.",
        ) for key in parameters
    }

    def put(key: str, value: Any, source: str, status: str, note: str, **extra: Any) -> None:
        parameters[key] = value
        provenance[key] = ParameterValueProvenance(source, status, note, **extra)

    draw_to_parameter = _DRAW_TO_PARAMETER
    for draw_name, targets in draw_to_parameter.items():
        for key in targets:
            put(
                key, parameters[key], "verified cell/RPT 11D joint draw",
                "Joule_adapted_effective_parameter",
                "The theta concentration is for the RPT100 discharge start; R_f remains the 5 nm effective-film mapping.",
                eleven_d_parameter=draw_name, physical_value=draw[draw_name],
            )

    rows = {row["parameter"]: row for row in audit["missing_parameter_transfer_matrix"]}
    for key, (value, source, _) in _table_value_map(audit).items():
        row = rows[key]
        put(key, value, source, "Li2025_to_MJ1_transfer_hypothesis",
            row["mj1_transferability"] + " " + row["required_mapping"])

    state_parameters = {
        "Initial inner SEI thickness [m]": ("initial_inner_sei_thickness_m", mechanistic_state.initial_inner_sei_thickness_m),
        "Initial outer SEI thickness [m]": ("initial_outer_sei_thickness_m", mechanistic_state.initial_outer_sei_thickness_m),
        "Initial SEI on cracks thickness [m]": ("initial_sei_on_cracks_thickness_m", mechanistic_state.initial_sei_on_cracks_thickness_m),
        "Initial plated lithium concentration [mol.m-3]": ("initial_plated_lithium_concentration_mol_m3", mechanistic_state.initial_plated_lithium_concentration_mol_m3),
        "Initial concentration in electrolyte [mol.m-3]": ("initial_electrolyte_concentration_mol_m3", mechanistic_state.initial_electrolyte_concentration_mol_m3),
        "Negative electrode initial crack length [m]": ("negative_crack_length_m", mechanistic_state.negative_crack_length_m),
        "Negative electrode initial crack width [m]": ("negative_crack_width_m", mechanistic_state.negative_crack_width_m),
        "Negative electrode number of cracks per unit area [m-2]": ("negative_crack_density_per_m2", mechanistic_state.negative_crack_density_per_m2),
    }
    for key, (field, value) in state_parameters.items():
        put(key, value, mechanistic_state.field_provenance[field], mechanistic_state.source_status,
            "Explicit caller-supplied RPT100 state; no M50 fresh state or R_f thickness inference.")
    planar_sei = (mechanistic_state.initial_inner_sei_thickness_m
                  + mechanistic_state.initial_outer_sei_thickness_m)
    put(
        "Initial SEI thickness [m]", planar_sei,
        mechanistic_state.field_provenance["initial_inner_sei_thickness_m"] + "; " +
        mechanistic_state.field_provenance["initial_outer_sei_thickness_m"],
        mechanistic_state.source_status,
        "Explicit planar inner+outer sum used as the restart-local L_SEI,0 in gamma=gamma0*L_SEI,0/L_SEI; not inferred from R_f.",
    )

    functions = dict(function_overrides or {})
    allowed_functions = {"Negative electrode volume change", "Positive electrode volume change"}
    if set(functions) - allowed_functions:
        raise JouleMJ17DFixedParameterError(
            f"unsupported function overrides: {sorted(set(functions) - allowed_functions)}"
        )
    for key, hypothesis in functions.items():
        if not isinstance(hypothesis, PyBaMMFunctionHypothesis):
            raise JouleMJ17DFixedParameterError(f"{key} needs a function and explicit provenance")
        _validate_function_hypothesis(key, hypothesis, pybamm)
        put(key, hypothesis.function, hypothesis.source_reference, hypothesis.status, hypothesis.rationale)
    if "Positive electrode volume change" not in parameters:
        put(
            "Positive electrode volume change", _positive_volume_change_candidate,
            "PyBaMM 26.4.3 OKane2022.py::volume_change_Ai2020",
            "M50_to_MJ1_NMC_transfer_hypothesis",
            "omega*c_s_max*sto with MJ1 c_s_max; response is not MJ1-validated.",
        )
    if "Negative electrode volume change" not in parameters:
        provenance["Negative electrode volume change"] = ParameterValueProvenance(
            "caller-supplied MJ1 composite function required", "required_caller_function_missing",
            "No graphite-only default is inserted; explicit source/rationale is required.",
        )

    context = _load_source_audit_context(source_audit_path)
    put("SEI growth activation energy [J.mol-1]",
        float(context["sei_growth_activation_energy_j_per_mol"]),
        "li2025_7d_source_audit.json::frozen_25c_context", "frozen_25C_transfer_context",
        "Fixed reference only; not a 7D coordinate or MJ1 estimate.")
    put("Negative electrode diffusivity activation energy [J.mol-1]",
        float(context["negative_solid_diffusivity_activation_energy_j_per_mol"]),
        "li2025_7d_source_audit.json::frozen_25c_context", "frozen_25C_transfer_context",
        "Fixed reference only at the registered 298.15 K context.")
    table8 = audit["li2025_reference_fixed_values"]["table_8_negative_sei_and_electrolyte"]
    put("Ratio of lithium moles to SEI moles", float(table8["ratio_lithium_moles_to_sei_moles"]),
        "Li2025 Supplementary Table 8", "M50T_to_MJ1_SEI_transfer_hypothesis",
        "Explicit transfer candidate; replaces the MJ1 BOL placeholder 0.1.")
    plating_scale = _finite_real(plating_state_scale_mol_m3, "plating_state_scale_mol_m3")
    if plating_scale <= 0:
        raise JouleMJ17DFixedParameterError("plating_state_scale_mol_m3 must be positive")
    put("Typical plated lithium concentration [mol.m-3]", plating_scale,
        "PyBaMM 26.4.3 OKane2022.py reference 1000 mol/m3; explicit pilot scale",
        "numerical_scale_transfer_hypothesis",
        "State-variable numerical scale; changing it does not assert a different MJ1 plated-lithium measurement.")

    for spec in specs:
        value = physical_7d[spec.name]
        for target in spec.targets:
            put(target, value, "explicit 7D vector + mj1_li2025_7d_informative_prior.json",
                "explicit_7D_parameter_input", f"Role: {seven_d_role}; not inferred from 11D.",
                seven_d_parameter=spec.name,
                log10_value=float(vector[PARAMETER_ORDER.index(spec.name)]),
                physical_value=float(value))
    # The 7D mapper requires these names to exist before it applies its source formulas.
    for key in ("Dead lithium decay rate [s-1]", "Exchange-current density for plating [A.m-2]",
                "Exchange-current density for stripping [A.m-2]", "Negative electrode cracking rate"):
        parameters[key] = None
    parameters = apply_li2025_7d_parameters(
        parameters, vector, source_audit_path=source_audit_path
    )
    if any(value is None for value in parameters.values()):
        raise JouleMJ17DFixedParameterError("a required 7D function bridge was not populated")
    mapped_functions = {
        "Dead lithium decay rate [s-1]": (
            "dead_lithium_decay_constant", "gamma=gamma0*L_SEI,0/L_SEI; L_SEI,0 is the explicit planar sum."
        ),
        "Exchange-current density for plating [A.m-2]": (
            "plating_rate_constant", "i0_plating=F*k_Li*c_e."
        ),
        "Exchange-current density for stripping [A.m-2]": (
            "plating_rate_constant", "i0_stripping=F*k_Li*c_Li."
        ),
        "Negative electrode cracking rate": (
            "negative_cracking_rate_factor", "Temperature-constant at 298.15 K; prior has no activation energy."
        ),
    }
    for key, (name, note) in mapped_functions.items():
        provenance[key] = ParameterValueProvenance(
            "PyBaMM 26.4.3 OKane2022 interface + explicit 7D vector",
            "source_function_bridge_applied",
            note + " No MJ1 output-sensitivity check has been run.",
            seven_d_parameter=name,
            log10_value=float(vector[PARAMETER_ORDER.index(name)]),
            physical_value=physical_7d[name],
        )
    for key, value in frozen_keys.items():
        if not _same_parameter_value(parameters.get(key), value):
            raise JouleMJ17DFixedParameterError(f"frozen MJ1 geometry/OCP changed: {key}")

    try:
        parameter_values = pybamm.ParameterValues(parameters)
        parameter_values.update(
            {"Initial negative dead lithium concentration [mol.m-3]":
             mechanistic_state.initial_dead_lithium_concentration_mol_m3},
            check_already_exists=False,
        )
        model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options())
        required_model_keys = {str(parameter) for parameter in model.parameters}
    except Exception as exc:
        raise JouleMJ17DFixedParameterError(f"PyBaMM 26.4.3 parameter/model inspection failed: {exc}") from exc
    provenance["Initial negative dead lithium concentration [mol.m-3]"] = (
        ParameterValueProvenance(
            mechanistic_state.field_provenance["initial_dead_lithium_concentration_mol_m3"],
            "custom_model_initial_condition_override",
            "Forward must apply this explicit value to model.initial_conditions; the PyBaMM submodel default remains zero.",
        )
    )
    available = set(parameter_values.keys())
    missing_model_keys = tuple(sorted(required_model_keys - available))
    audited_missing_keys = tuple(sorted(set(audited_keys) - available))
    for key in missing_model_keys:
        provenance.setdefault(key, ParameterValueProvenance(
            "current PyBaMM 26.4.3 DFN parameter interface", "required_parameter_missing",
            "No fallback value is inserted."))

    field_sources = dict(mechanistic_state.field_provenance) | dict(reservoir_state.field_provenance)
    conditioning = {
        "role": "cell_rpt_effective_discharge_start",
        "cell_id": eleven_d_draw.cell_id, "rpt_cycle": eleven_d_draw.rpt_cycle,
        "draw_index": eleven_d_draw.draw_index,
        "theta_n_init": draw["theta_n_init"], "theta_p_init": draw["theta_p_init"],
        "initial_dead_lithium_concentration_mol_m3": mechanistic_state.initial_dead_lithium_concentration_mol_m3,
        "dead_lithium_parameter_values_override_present": True,
        "dead_lithium_model_initial_condition_applied": False,
        "model_cycle101_start_solution_ready": False,
        "next_required_transition": "run the RPT continuation; use its returned solution at M cycle 101",
    }
    warnings = [
        "Table 6/8/9 and positive-volume-function values are transfer hypotheses, not MJ1 truth.",
        "R_f remains the effective R_f/5 nm film mapping; no SEI thickness is inferred from it.",
        "The 11D theta state is for RPT100 start and must not directly start cycle-101 M.",
        "External dry-out evolution and Li/EC/volume conservation are not implemented here.",
        "Dead-Li concentration is in ParameterValues but still needs model.initial_conditions override.",
    ]
    return JouleMJ17DFixedParameterCandidate(
        parameter_values=parameter_values, parameter_provenance=provenance,
        state_provenance=field_sources, missing_model_keys=missing_model_keys,
        audited_missing_keys=audited_missing_keys, model_keys_verified=True,
        seven_d_log10_values=tuple(float(v) for v in vector), seven_d_values=physical_7d,
        seven_d_role=seven_d_role, draw_index=eleven_d_draw.draw_index,
        rpt100_conditioning_state=conditioning, reservoir_state=reservoir_state,
        warnings=tuple(warnings), pybamm_version=pybamm_version,
        dead_lithium_model_initial_condition_applied=False, model_ready=False,
    )


@dataclass(frozen=True)
class EndpointFixedParameterCandidate:
    """Endpoint-correction parameters: new 11D keys and fixed interval 7D.

    This is not an RPT100 candidate: it has no RPT100 mechanistic state,
    reservoir state, or draw index. The source ParameterValues remain the
    owner of all fixed geometry, OCP, and transferred mechanistic values.
    """

    parameter_values: Any
    parameter_provenance: Mapping[str, ParameterValueProvenance]
    seven_d_log10_values: tuple[float, ...]
    seven_d_values: Mapping[str, float]
    seven_d_role: str
    source_parameter_values: Any
    sei_reference_thickness_m: float

    def __post_init__(self) -> None:
        vector = tuple(_finite_real(value, "seven_d_log10_values") for value in self.seven_d_log10_values)
        if len(vector) != 7:
            raise JouleMJ17DFixedParameterError(
                "endpoint candidate must retain all seven log10 coordinates"
            )
        reference = _finite_real(self.sei_reference_thickness_m, "sei_reference_thickness_m")
        if reference <= 0:
            raise JouleMJ17DFixedParameterError("sei_reference_thickness_m must be positive")
        object.__setattr__(self, "seven_d_log10_values", vector)
        object.__setattr__(self, "sei_reference_thickness_m", reference)


def build_endpoint_fixed_parameter_candidate(
    *,
    source_parameter_values: Any,
    sampling_parameter_names: Sequence[str],
    physical_parameters_by_name: Mapping[str, float],
    seven_d_log10_values: Sequence[float],
    seven_d_role: str,
    sei_reference_thickness_m: float,
) -> EndpointFixedParameterCandidate:
    """Copy one endpoint source parameter set and replace explicit 11D/7D keys.

    The source must already be a completed candidate's ParameterValues. This
    function does not rebuild the mechanistic state, reservoir, geometry, or
    OCP values, and it never refreshes the source ``L_SEI,ref``.
    """
    from configs.cell_specs.lg_mj1_spec import get_base_params_mj1
    from identification_7d.prior import apply_li2025_7d_parameters

    names = tuple(sampling_parameter_names)
    if len(names) != 11 or names != _EXPECTED_11D_CONFIG_NAMES:
        raise JouleMJ17DFixedParameterError(
            "endpoint 11D candidate must retain all eleven registered names/order"
        )
    if not isinstance(physical_parameters_by_name, Mapping):
        raise JouleMJ17DFixedParameterError("physical_parameters_by_name must be a mapping")
    if set(physical_parameters_by_name) != set(names):
        raise JouleMJ17DFixedParameterError(
            "physical_parameters_by_name must use the same complete eleven names"
        )
    physical_values = [
        _finite_real(physical_parameters_by_name[name], name) for name in names
    ]
    _validate_11d_physical_draw(physical_values)
    short_values = {
        _ENDPOINT_PRIOR_TO_SHORT[name]: value
        for name, value in zip(names, physical_values, strict=True)
    }

    if not hasattr(source_parameter_values, "copy") or not hasattr(
        source_parameter_values, "update"
    ):
        raise JouleMJ17DFixedParameterError(
            "source_parameter_values must be a copyable PyBaMM ParameterValues"
        )
    updated = source_parameter_values.copy()
    try:
        source_lsei = _finite_real(
            source_parameter_values["Initial SEI thickness [m]"],
            "Initial SEI thickness [m]",
        )
    except (KeyError, TypeError) as exc:
        raise JouleMJ17DFixedParameterError(
            "source ParameterValues lacks Initial SEI thickness [m]"
        ) from exc
    requested_lsei = _finite_real(sei_reference_thickness_m, "sei_reference_thickness_m")
    if not math.isclose(source_lsei, requested_lsei, rel_tol=0.0, abs_tol=1e-15):
        raise JouleMJ17DFixedParameterError(
            "endpoint L_SEI,ref differs from the source SEI thickness"
        )

    base_order = (
        "D_s_n", "D_s_p", "k_n", "k_p", "D_e", "sigma_e", "R_f",
        "eps_s_n", "eps_s_p", "theta_n_init", "theta_p_init",
    )
    derived = get_base_params_mj1([short_values[name] for name in base_order])
    vector, physical_7d, specs = _load_seven_d_vector(seven_d_log10_values, seven_d_role)

    missing: list[str] = []
    for targets in _DRAW_TO_PARAMETER.values():
        for key in targets:
            if key not in source_parameter_values:
                missing.append(key)
    for spec in specs:
        for key in spec.targets:
            if key not in source_parameter_values:
                missing.append(key)
    if missing:
        raise JouleMJ17DFixedParameterError(
            f"source ParameterValues is missing endpoint target keys: {sorted(set(missing))}"
        )

    for targets in _DRAW_TO_PARAMETER.values():
        for key in targets:
            updated[key] = derived[key]
    updated = apply_li2025_7d_parameters(updated, vector)
    if not math.isclose(
        float(updated["Initial SEI thickness [m]"]), source_lsei, rel_tol=0.0, abs_tol=1e-15
    ):
        raise JouleMJ17DFixedParameterError(
            "applying the fixed 7D vector changed the source L_SEI,ref"
        )

    provenance: dict[str, ParameterValueProvenance] = {}
    for short_name, targets in _DRAW_TO_PARAMETER.items():
        for key in targets:
            provenance[key] = ParameterValueProvenance(
                "explicit endpoint 11D candidate",
                "Joule_adapted_effective_parameter",
                "Endpoint correction input; not a new parameter-truth identification.",
                eleven_d_parameter=short_name,
                physical_value=short_values[short_name],
            )
    for spec in specs:
        for key in spec.targets:
            if seven_d_role == "interval_posterior_mean":
                source = "explicit interval posterior mean"
                note = "Fixed 7D coefficient inherited from the adjacent-RPT interval result."
            elif seven_d_role == "posterior_validation_draw":
                source = "explicit interval posterior validation draw"
                note = (
                    "Fixed 7D coefficient from the actual adjacent-RPT posterior validation "
                    "draw; not an interval mean."
                )
            elif seven_d_role in {"track_a_sei2d_posterior_mean", "track_a_posterior_draw"}:
                source = "explicit Track A SEI-2D assimilation 7D vector"
                note = (
                    "Track A identifiable 2D SEI posterior coordinate paired with explicit "
                    "prior-domain weak coordinates; uncalibrated_fisher_ruler_fallback noise."
                )
            else:
                source = f"explicit 7D {seven_d_role}"
                note = (
                    f"Fixed 7D coefficient supplied with role {seven_d_role}; "
                    "not inferred from the 11D candidate."
                )
            provenance[key] = ParameterValueProvenance(
                source,
                seven_d_role,
                note,
                seven_d_parameter=spec.name,
            )

    return EndpointFixedParameterCandidate(
        parameter_values=updated,
        parameter_provenance=provenance,
        seven_d_log10_values=tuple(float(value) for value in vector),
        seven_d_values=dict(physical_7d),
        seven_d_role=seven_d_role,
        source_parameter_values=source_parameter_values,
        sei_reference_thickness_m=source_lsei,
    )


def _validate_11d_physical_draw(values: Sequence[float]) -> None:
    from data_processing.mj1_raw_qv import load_config
    from identification_11d.startpoint_prior import domain_diagnostics

    config = load_config(DEFAULT_11D_CONFIG_PATH)
    params = config["prior"]["parameters"]
    if tuple(item["name"] for item in params) != _EXPECTED_11D_CONFIG_NAMES:
        raise JouleMJ17DFixedParameterError("11D physical-config parameter names/order changed")
    physical = np.asarray(values, dtype=float)
    if physical.shape != (11,) or not np.isfinite(physical).all():
        raise JouleMJ17DFixedParameterError("11D draw must contain eleven finite physical values")
    model_coordinates = physical.copy()
    for index, item in enumerate(params):
        lower, upper = float(item["low"]), float(item["high"])
        if item["log10"]:
            lower, upper = 10.0**lower, 10.0**upper
            if physical[index] <= 0:
                raise JouleMJ17DFixedParameterError(f"{item['name']} must be positive")
            model_coordinates[index] = math.log10(physical[index])
        if not lower <= physical[index] <= upper:
            raise JouleMJ17DFixedParameterError(f"{item['name']} is outside the 11D prior box")
    domain = domain_diagnostics(model_coordinates[None, :], config)
    if not bool(domain["valid"][0]):
        raise JouleMJ17DFixedParameterError(
            "selected 11D draw is outside the registered geometry/OCV conditioned domain"
        )


def _pybamm_module() -> Any:
    try:
        import pybamm
    except ImportError as exc:
        raise JouleMJ17DFixedParameterError("PyBaMM 26.4.3 is required") from exc
    return pybamm


def _require_pybamm_26_4_3() -> str:
    pybamm = _pybamm_module()
    version = str(getattr(pybamm, "__version__", ""))
    if version != "26.4.3":
        raise JouleMJ17DFixedParameterError(
            f"this audited candidate requires PyBaMM 26.4.3, found {version or 'unknown'}"
        )
    return version


def _same_parameter_value(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, Real) and isinstance(right, Real):
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=0.0)
    return left == right
