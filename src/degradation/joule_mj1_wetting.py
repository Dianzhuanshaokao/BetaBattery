"""Experimental MJ1 electrolyte wetting feedback with fixed physical geometry.

The physical pore fraction still follows PyBaMM's reaction-driven porosity
law. A separate cycle-boundary wetting fraction scales electrolyte-filled
porosity for concentration and transport. An optional reaction-area branch
uses the same wetting input for main kinetics and the SEI/plating volumetric
sources; dynamic EC chemistry and an explicit inactive-solid Li pool remain
outside this module.
"""

from __future__ import annotations

import math


WETTING_INPUT = "Joule MJ1 electrolyte wetting fraction"


def require_wetting_fraction(value: float) -> float:
    wetting = float(value)
    if not math.isfinite(wetting) or not 0 < wetting <= 1:
        raise ValueError("MJ1 electrolyte wetting fraction must be in (0, 1]")
    return wetting


def build_joule_mj1_transport_wetting_dfn(*, reaction_area_feedback: bool = False):
    """Build an experimental DFN with separate structural and liquid porosity.

    The same fixed area and layer dimensions remain in ParameterValues. The
    input wetting fraction is uniform across the cell during one protocol
    batch, then may be updated at the next cycle boundary by an accepted
    external Li/EC/volume ledger.
    """
    import pybamm
    from pybamm.models.submodels.porosity.reaction_driven_porosity import ReactionDriven

    from degradation.li2025_7d_parameters import li2025_7d_model_options

    class WettingAwarePorosity(ReactionDriven):
        def get_coupled_variables(self, variables):
            variables = super().get_coupled_variables(variables)
            structural = {}
            for domain in self.options.whole_cell_domains:
                domain_name = domain.capitalize()
                physical = variables[f"{domain_name} porosity"]
                structural[domain] = physical
                variables[f"Physical {domain} porosity"] = physical
                variables[f"X-averaged physical {domain} porosity"] = (
                    pybamm.x_average(physical)
                )
            wetting = pybamm.InputParameter(WETTING_INPUT)
            liquid = {
                domain: wetting * physical
                for domain, physical in structural.items()
            }
            variables.update(self._get_standard_porosity_variables(liquid))
            variables[WETTING_INPUT] = wetting
            return variables

    def wet_area_variables(submodel, variables):
        domain, Domain = submodel.domain_Domain
        phase_name = submodel.phase_name
        local_key = f"{Domain} electrode {phase_name}surface area to volume ratio [m-1]"
        average_key = (
            f"X-averaged {domain} electrode {phase_name}surface area to volume ratio [m-1]"
        )
        copied = variables.copy()
        wetting = pybamm.InputParameter(WETTING_INPUT)
        copied[local_key] = wetting * variables[local_key]
        copied[average_key] = wetting * variables[average_key]
        return copied

    def wet_volumetric_outputs(submodel, variables, parent_method):
        computed = parent_method(wet_area_variables(submodel, variables))
        domain, Domain = submodel.domain_Domain
        reaction_name = submodel.reaction_name
        return {
            f"{Domain} electrode {reaction_name}volumetric interfacial current density [A.m-3]": (
                computed[f"{Domain} electrode {reaction_name}volumetric interfacial current density [A.m-3]"]
            ),
            f"X-averaged {domain} electrode {reaction_name}volumetric interfacial current density [A.m-3]": (
                computed[f"X-averaged {domain} electrode {reaction_name}volumetric interfacial current density [A.m-3]"]
            ),
        }

    if reaction_area_feedback:
        from pybamm.models.submodels.interface.lithium_plating.plating import Plating
        from pybamm.models.submodels.interface.sei.sei_growth import SEIGrowth

        class WettedInterfaceUtilisation(pybamm.interface_utilisation.Full):
            def get_fundamental_variables(self):
                utilisation = pybamm.FullBroadcast(
                    pybamm.InputParameter(WETTING_INPUT),
                    f"{self.domain} electrode",
                    "current collector",
                )
                return self._get_standard_interface_utilisation_variables(utilisation)

        class WettedSEIGrowth(SEIGrowth):
            def _get_standard_volumetric_current_density_variables(self, variables):
                return wet_volumetric_outputs(
                    self, variables,
                    super()._get_standard_volumetric_current_density_variables,
                )

            def set_rhs(self, variables):
                super().set_rhs(wet_area_variables(self, variables))

        class WettedPlating(Plating):
            def _get_standard_volumetric_current_density_variables(self, variables):
                return wet_volumetric_outputs(
                    self, variables,
                    super()._get_standard_volumetric_current_density_variables,
                )

    model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options(), build=False)
    prior_porosity = model.submodels["porosity"]
    if not isinstance(prior_porosity, ReactionDriven):
        raise RuntimeError("MJ1 7D DFN no longer uses PyBaMM reaction-driven porosity")
    model.submodels["porosity"] = WettingAwarePorosity(
        model.param, model.options, prior_porosity.x_average
    )
    if reaction_area_feedback:
        for domain in ("negative", "positive"):
            model.submodels[f"{domain.capitalize()} interface utilisation"] = (
                WettedInterfaceUtilisation(model.param, domain, model.options)
            )
        for key, cracks in (("negative primary sei", False), ("negative primary sei on cracks", True)):
            if not isinstance(model.submodels[key], SEIGrowth):
                raise RuntimeError(f"MJ1 7D DFN lacks expected active SEI submodel {key}")
            model.submodels[key] = WettedSEIGrowth(
                model.param, "negative", model.options, phase="primary", cracks=cracks
            )
        key = "negative primary lithium plating"
        if not isinstance(model.submodels[key], Plating):
            raise RuntimeError("MJ1 7D DFN lacks the partially reversible plating submodel")
        model.submodels[key] = WettedPlating(
            model.param, "negative", False, model.options, phase="primary"
        )
    model.build_model()
    for domain in ("negative electrode", "separator", "positive electrode"):
        if f"X-averaged physical {domain} porosity" not in model.variables:
            raise RuntimeError(f"structural porosity output is absent for {domain}")
    return model
