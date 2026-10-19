"""Experimental MJ1 electrolyte wetting feedback with fixed physical geometry.

The physical pore fraction still follows PyBaMM's reaction-driven porosity
law. A separate cycle-boundary wetting fraction scales electrolyte-filled
porosity for concentration and transport. This is a transport-only hypothesis:
it does not yet scale active reaction area or implement dynamic EC chemistry.
"""

from __future__ import annotations

import math


WETTING_INPUT = "Joule MJ1 electrolyte wetting fraction"


def require_wetting_fraction(value: float) -> float:
    wetting = float(value)
    if not math.isfinite(wetting) or not 0 < wetting <= 1:
        raise ValueError("MJ1 electrolyte wetting fraction must be in (0, 1]")
    return wetting


def build_joule_mj1_transport_wetting_dfn():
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

    model = pybamm.lithium_ion.DFN(options=li2025_7d_model_options(), build=False)
    prior_porosity = model.submodels["porosity"]
    if not isinstance(prior_porosity, ReactionDriven):
        raise RuntimeError("MJ1 7D DFN no longer uses PyBaMM reaction-driven porosity")
    model.submodels["porosity"] = WettingAwarePorosity(
        model.param, model.options, prior_porosity.x_average
    )
    model.build_model()
    for domain in ("negative electrode", "separator", "positive electrode"):
        if f"X-averaged physical {domain} porosity" not in model.variables:
            raise RuntimeError(f"structural porosity output is absent for {domain}")
    return model
