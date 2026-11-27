"""Experimental DFN for one accessible domain at fixed MJ1 physical geometry.

The domain fraction multiplies electrochemical area and all inventories once;
current density is defined on that same area. Local porosity and interface
utilisation retain their original definitions. This is a constant-fraction
batch model. A change of fraction requires an explicit solid dry-pool and
electrolyte mass handoff, which this builder does not perform.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
import math


ACCESSIBLE_DOMAIN_INPUT = "Joule MJ1 accessible electrode domain fraction"


@dataclass(frozen=True)
class SolidLithiumInventory:
    """Candidate solid Li amounts; mechanical LAM is accounted separately."""

    negative_particles_mol: float
    positive_particles_mol: float
    planar_sei_mol: float
    crack_sei_mol: float
    plated_mol: float
    dead_mol: float

    def __post_init__(self):
        for field in fields(self):
            value = float(getattr(self, field.name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"solid Li inventory {field.name} must be finite and nonnegative")
            object.__setattr__(self, field.name, value)


@dataclass(frozen=True)
class SolidDomainTransfer:
    fraction_before: float
    fraction_after: float
    wetted: SolidLithiumInventory
    dry_increment: SolidLithiumInventory
    transferred: SolidLithiumInventory


def transfer_solid_to_dry_domain(
    wetted: SolidLithiumInventory,
    dry_increment_before: SolidLithiumInventory,
    *,
    fraction_before: float,
    fraction_after: float,
) -> SolidDomainTransfer:
    """Partition a representative wet domain at unchanged local solid states.

    Dry amounts are increments since the explicit RPT100 candidate anchor;
    this does not assign unknown pre-anchor absolute inventories to zero.
    The caller must map electrolyte and state vectors separately. Rewetting
    cannot be reconstructed from aggregate dry amounts alone and is rejected.
    """
    if not isinstance(wetted, SolidLithiumInventory) or not isinstance(dry_increment_before, SolidLithiumInventory):
        raise TypeError("explicit wet inventory and prior dry increment are required")
    before, after = float(fraction_before), float(fraction_after)
    if not all(math.isfinite(value) and 0 < value <= 1 for value in (before, after)):
        raise ValueError("accessible domain fractions must be in (0, 1]")
    if after > before:
        raise ValueError("rewetting requires an explicit model of the stored dry states")
    ratio = after / before
    remaining = {}
    transferred = {}
    dry = {}
    for field in fields(wetted):
        name = field.name
        remaining[name] = ratio * getattr(wetted, name)
        transferred[name] = getattr(wetted, name) - remaining[name]
        dry[name] = getattr(dry_increment_before, name) + transferred[name]
    return SolidDomainTransfer(
        before, after,
        SolidLithiumInventory(**remaining),
        SolidLithiumInventory(**dry),
        SolidLithiumInventory(**transferred),
    )


def initialise_wetted_domain_from_state(
    model,
    source_solution,
    *,
    fraction_before: float,
    fraction_after: float,
    liquid_lithium_before_mol: float,
    liquid_lithium_after_mol: float,
) -> dict:
    """Map physical ICs and liquid Li into a smaller accessible domain.

    Local solid states are copied unchanged. Electrolyte porosity-times-
    concentration is multiplied uniformly to preserve its spatial profile
    while matching the supplied pre/post liquid amounts and domain areas.
    This is an explicit mixing hypothesis, not a measured RPT preparation.
    The solid dry-pool transfer must be recorded separately by the caller.
    No ODE or algebraic consistency solve is performed here.
    """
    import pybamm

    from mscc_simulation.wetting import WETTING_INPUT

    before, after = float(fraction_before), float(fraction_after)
    old_li, new_li = float(liquid_lithium_before_mol), float(liquid_lithium_after_mol)
    if not all(math.isfinite(value) and 0 < value <= 1 for value in (before, after)):
        raise ValueError("accessible domain fractions must be in (0, 1]")
    if after > before:
        raise ValueError("rewetting requires an explicit model of the stored dry states")
    if not all(math.isfinite(value) and value > 0 for value in (old_li, new_li)):
        raise ValueError("explicit positive pre/post liquid lithium amounts are required")
    if not isinstance(model, pybamm.BaseModel) or model.is_discretised:
        raise TypeError("an undiscretised accessible-domain model is required")
    if ACCESSIBLE_DOMAIN_INPUT not in model.variables or not hasattr(model.param, "physical_electrode_area"):
        raise ValueError("target model does not implement the accessible-domain area contract")
    if not isinstance(source_solution, pybamm.Solution) or not source_solution.all_models:
        raise TypeError("an explicit solved source state is required")
    source_model = source_solution.all_models[-1]
    if dict(source_model.options) != dict(model.options):
        raise ValueError("source and target model mechanisms differ")
    source_inputs = source_solution.all_inputs[-1]
    if WETTING_INPUT in source_inputs:
        raise ValueError("the earlier porosity/utilisation wetting model is not an accessible-domain state")
    if ACCESSIBLE_DOMAIN_INPUT in source_inputs:
        value = source_inputs[ACCESSIBLE_DOMAIN_INPUT]
        source_fraction = float(value.item() if hasattr(value, "item") else value)
        if not math.isclose(source_fraction, before, rel_tol=0, abs_tol=1e-12):
            raise ValueError("source input does not match the declared domain fraction")
    elif before != 1:
        raise ValueError("an original full-domain source must have fraction_before=1")
    electrolyte = [v for v in model.initial_conditions if v.name == "Porosity times concentration [mol.m-3]"]
    if len(electrolyte) != 1:
        raise ValueError("target requires exactly one whole-cell electrolyte amount state")
    multiplier = (new_li / old_li) * (before / after)
    model.set_initial_conditions_from(source_solution, inputs={ACCESSIBLE_DOMAIN_INPUT: after})
    variable = electrolyte[0]
    model.initial_conditions[variable] = multiplier * model.initial_conditions[variable]
    return {
        "fraction_before": before,
        "fraction_after": after,
        "required_inputs": {ACCESSIBLE_DOMAIN_INPUT: after},
        "liquid_lithium_before_mol": old_li,
        "liquid_lithium_after_mol": new_li,
        "electrolyte_concentration_multiplier": multiplier,
        "local_solid_states_modified": False,
        "source_state_vectors_modified": False,
        "mixing_hypothesis": "uniform_multiplier_preserves_electrolyte_profile_shape",
        "solver_executed": False,
    }


def build_joule_mj1_wetted_domain_dfn(
    *,
    positive_current_candidate=False,
    material_volume_porosity_candidate=False,
    model_option_overrides=None,
    submodel_hook=None,
    metal_porosity_lambda=1.0,
    metal_porosity_reference_profile=None,
):
    """Build the selected 7D mechanisms with a separate accessible area.

    The caller supplies audited MJ1 ParameterValues and a fraction in (0, 1].
    Physical width, height, thickness, nominal capacity and temperature are
    preserved. This model must not also receive transport-porosity or kinetic
    utilisation multipliers from the earlier wetting hypothesis. The optional
    material-volume porosity candidate is installed only when explicitly enabled.
    """
    import pybamm

    if type(material_volume_porosity_candidate) is not bool:
        raise TypeError("material_volume_porosity_candidate must be a bool")

    from identification_7d.prior import li2025_7d_model_options

    if model_option_overrides is not None and not isinstance(model_option_overrides, dict):
        from collections.abc import Mapping

        if not isinstance(model_option_overrides, Mapping):
            raise TypeError("model_option_overrides must be a mapping or None")
    if submodel_hook is not None and not callable(submodel_hook):
        raise TypeError("submodel_hook must be callable or None")
    if isinstance(metal_porosity_lambda, bool):
        raise TypeError("metal_porosity_lambda must be numeric")
    try:
        metal_lambda = float(metal_porosity_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError("metal_porosity_lambda must be finite and in [0, 1]") from exc
    if not math.isfinite(metal_lambda) or not (0.0 <= metal_lambda <= 1.0):
        raise ValueError("metal_porosity_lambda must be finite and in [0, 1]")

    class AccessibleDomainParameters(pybamm.LithiumIonParameters):
        def _set_parameters(self):
            self.physical_electrode_area = self.geo.A_cc
            self.geo = copy.copy(self.geo)
            self.geo.A_cc = (
                pybamm.InputParameter(ACCESSIBLE_DOMAIN_INPUT)
                * self.physical_electrode_area
            )
            # Domain initial capacities and Li inventories must be constructed
            # after setting accessible area; replacing A_cc afterwards misses
            # these cached expressions.
            super()._set_parameters()
            # The shared electrical parameters use the physical geometry.
            # Experiment CC steps recreate this external-circuit expression.
            self.current_density_with_time = self.current_with_time / self.A_cc

    class AccessibleLossOutputs:
        def _get_standard_concentration_variables(self, *args, **kwargs):
            variables = super()._get_standard_concentration_variables(*args, **kwargs)
            # PyBaMM 26.4.3 uses L_y*L_z, rather than A_cc, in these
            # inventory outputs. Local concentrations and their RHS remain
            # unchanged; only total mol/Ah use the accessible volume.
            fraction = self.param.A_cc / self.param.physical_electrode_area
            return {
                name: fraction * value if name.startswith((
                    "Loss of lithium to ", "Loss of capacity to ",
                )) else value
                for name, value in variables.items()
            }

    class AccessibleSEIGrowth(AccessibleLossOutputs, pybamm.sei.SEIGrowth):
        pass

    class AccessiblePlating(AccessibleLossOutputs, pybamm.lithium_plating.Plating):
        pass

    model_options = li2025_7d_model_options()
    if model_option_overrides:
        model_options.update({
            key: tuple(value) if isinstance(value, list) else value
            for key, value in model_option_overrides.items()
        })
    model = pybamm.lithium_ion.DFN(options=model_options, build=False)
    model.param = AccessibleDomainParameters(model.options)
    model.set_standard_output_variables()
    model.submodels.clear()
    model.set_submodels(build=False)
    for key, submodel in list(model.submodels.items()):
        if isinstance(submodel, pybamm.sei.SEIGrowth):
            model.submodels[key] = AccessibleSEIGrowth(
                model.param, submodel.domain, model.options,
                submodel.phase, cracks=submodel.reaction == "SEI on cracks",
            )
        elif isinstance(submodel, pybamm.lithium_plating.Plating):
            model.submodels[key] = AccessiblePlating(
                model.param, submodel.domain, submodel.x_average,
                model.options, submodel.phase,
            )
    if positive_current_candidate:
        from mscc_simulation.positive_current import (
            replace_positive_current_submodel,
        )

        replace_positive_current_submodel(model)
    if material_volume_porosity_candidate:
        from mscc_simulation.porosity import (
            replace_material_volume_porosity_submodel,
        )

        if metal_lambda == 1.0 and metal_porosity_reference_profile is None:
            replace_material_volume_porosity_submodel(model)
        else:
            replace_material_volume_porosity_submodel(
                model,
                metal_porosity_lambda=metal_lambda,
                metal_porosity_reference_profile=metal_porosity_reference_profile,
            )
    if submodel_hook is not None:
        submodel_hook(model)
    model.build_model()
    model.variables.update({
        "Joule MJ1 physical electrode area [m2]": model.param.physical_electrode_area,
        "Joule MJ1 accessible electrode area [m2]": model.param.A_cc,
        ACCESSIBLE_DOMAIN_INPUT: pybamm.InputParameter(ACCESSIBLE_DOMAIN_INPUT),
    })
    model.name = "Joule MJ1 DFN with accessible domain"
    if material_volume_porosity_candidate:
        model.name += " and material-volume porosity candidate"
    if model_option_overrides:
        model.name += " with equation-diagnostic model options"
    return model
