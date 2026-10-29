"""Isolated material-volume porosity candidate for the frozen MJ1 mechanisms.

This changes the porosity constitutive relation and hence coupled dynamics.
It is not a bookkeeping offset or a validated physical correction. Installation
is explicit and precedes model building; old checkpoints require a separate
handoff audit. No parameter values, reaction laws or solver controls are set.
"""

from collections.abc import MutableMapping

import pybamm


class MaterialVolumePorosity(pybamm.porosity.ReactionDriven):
    """Use material inventories instead of the native film-area convention.

    Planar SEI uses the fixed initial parameter reference ``a_typ*L_SEI0``;
    crack SEI keeps the original reference convention, whose constant initial
    inventory cancels in batch increments. Metal concentration is per electrode
    volume, so its occupied fraction is ``V_Li*(c_plated+c_dead)``. All three
    terms are dimensionless and are combined pointwise before averaging.
    """

    def __init__(self, param, options, x_average=False):
        if pybamm.__version__ != "26.4.3":
            raise ValueError("material-volume porosity candidate requires PyBaMM26.4.3")
        if options["working electrode"] != "both" or any(
            getattr(options, domain)["particle phases"] != "1"
            or getattr(options, domain)["particle size"] != "single"
            for domain in ("negative", "positive")
        ):
            raise ValueError("material-volume porosity requires a single-phase full cell")
        if x_average is not False:
            raise ValueError("material-volume porosity candidate is limited to the DFN form")
        super().__init__(param, options, x_average=False)

    def get_coupled_variables(self, variables):
        eps_dict = {}
        for domain in self.options.whole_cell_domains:
            short = domain.split()[0]
            domain_param = self.param.domain_params[short]
            if short == "separator":
                eps_dict[domain] = domain_param.epsilon_init
                continue
            Domain = short.capitalize()
            options = getattr(self.options, short)
            a_k = variables[f"{Domain} electrode surface area to volume ratio [m-1]"]
            phase = domain_param.prim
            if options["SEI"] == "none":
                planar = pybamm.Scalar(0)
            else:
                planar = (
                    a_k * variables[f"{Domain} SEI thickness [m]"]
                    - phase.a_typ * phase.L_sei_0
                )
            crack = (
                a_k * variables[f"{Domain} SEI on cracks thickness [m]"]
                * (variables[f"{Domain} electrode roughness ratio"] - 1)
            )
            if options["lithium plating"] == "none":
                metal = pybamm.Scalar(0)
            else:
                metal = self.param.V_bar_Li * (
                    variables[f"{Domain} lithium plating concentration [mol.m-3]"]
                    + variables[f"{Domain} dead lithium concentration [mol.m-3]"]
                )
            eps_dict[domain] = domain_param.epsilon_init - planar - crack - metal
        return self._get_standard_porosity_variables(eps_dict)


def replace_material_volume_porosity_submodel(model):
    """Replace only native porosity on an unbuilt model; never build it here."""
    if (getattr(model, "_built", None) is not False
            or getattr(model, "is_discretised", False)
            or getattr(model, "is_processed", False)):
        raise ValueError("material-volume porosity requires an unbuilt, unprocessed model")
    submodels = getattr(model, "submodels", None)
    if not isinstance(submodels, MutableMapping):
        raise ValueError("model.submodels must be a mutable mapping")
    original = submodels.get("porosity")
    if type(original) is not pybamm.porosity.ReactionDriven:
        raise ValueError("candidate replaces only the native ReactionDriven porosity")
    if original.param is not model.param or original.options is not model.options:
        raise ValueError("porosity must share the original model parameters and options")
    candidate = MaterialVolumePorosity(
        model.param, model.options, x_average=original.x_average,
    )
    submodels["porosity"] = candidate
    return candidate


def _symbolic_graph_metadata(model):
    """Describe unprocessed expressions without numerical evaluation."""
    import hashlib
    import json

    def state(symbol):
        return {
            'name': symbol.name,
            'type': type(symbol).__name__,
            'domains': dict(symbol.domains),
            'scale': str(getattr(symbol, 'scale', None)),
            'reference': str(getattr(symbol, 'reference', None)),
            'children': [state(child) for child in symbol.children],
        }

    coordinates = {
        name: [state(key) for key in getattr(model, name)]
        for name in ('rhs', 'algebraic', 'initial_conditions')
    }
    roots = list(model.variables.values())
    for name in ('rhs', 'algebraic', 'initial_conditions'):
        for key, expression in getattr(model, name).items():
            roots.extend((key, expression))
            roots.extend(s for s in (getattr(key, 'scale', None),
                getattr(key, 'reference', None)) if isinstance(s, pybamm.Symbol))
    parameters = set()
    seen = set()
    stack = roots[:]
    while stack:
        symbol = stack.pop()
        if symbol.id in seen:
            continue
        seen.add(symbol.id)
        if isinstance(symbol, (pybamm.Parameter, pybamm.FunctionParameter, pybamm.InputParameter)):
            parameters.add((type(symbol).__name__, symbol.name))
        stack.extend(symbol.children)
    porosity = {name: str(expression) for name, expression in model.variables.items()
        if name in ('Negative electrode porosity', 'Positive electrode porosity', 'Separator porosity')}
    if 'Negative electrode porosity' not in porosity:
        raise ValueError('negative electrode porosity expression is missing')
    return {
        'state_symbols': coordinates,
        'parameter_keys': [list(key) for key in sorted(parameters)],
        'submodel_classes': {name: type(value).__module__ + '.' + type(value).__qualname__
            for name, value in model.submodels.items()},
        'porosity_expression_sha256': hashlib.sha256(
            json.dumps(porosity, sort_keys=True).encode()).hexdigest(),
        'expression_node_count': len(seen),
    }


def audit_material_volume_porosity_graphs(publish_progress=None):
    """Build two symbolic graphs once, only under an independent execution gate.

    The CLI owns that gate. This function does not process parameters,
    discretise, evaluate equations, read states, or instantiate a solver.
    A symbolic match does not establish discrete coordinates or handoff safety.
    """
    from degradation.joule_mj1_spatial_average import corrected_spatial_averages
    from degradation.joule_mj1_wetted_domain import build_joule_mj1_wetted_domain_dfn

    models = {}
    with corrected_spatial_averages():
        for attempt, variant in enumerate(('native', 'material'), 1):
            if publish_progress:
                publish_progress({'event': 'model_build_started', 'variant': variant,
                    'factory_attempt': attempt})
            model = build_joule_mj1_wetted_domain_dfn(
                positive_current_candidate=True,
                material_volume_porosity_candidate=variant == 'material')
            models[variant] = _symbolic_graph_metadata(model)
            if publish_progress:
                publish_progress({'event': 'model_build_completed', 'variant': variant,
                    'completed_models': attempt})
    native, material = models['native'], models['material']
    checks = {
        'state_symbols_match': native['state_symbols'] == material['state_symbols'],
        'parameter_keys_match': native['parameter_keys'] == material['parameter_keys'],
        'other_submodel_classes_match':
            {k: v for k, v in native['submodel_classes'].items() if k != 'porosity'} ==
            {k: v for k, v in material['submodel_classes'].items() if k != 'porosity'},
        'porosity_expression_changed': native['porosity_expression_sha256'] != material['porosity_expression_sha256'],
    }
    if not all(checks.values()):
        raise ValueError(f'unexpected graph differences: {checks}')
    return {
        'actual_factory_calls': 2, **checks, 'models': models,
        'operations': dict.fromkeys(('parameter_processing', 'discretisation',
            'equation_evaluations', 'ic_solves', 'integrations', 'pickle_reads', 'training'), 0),
        'limitations': ['unprocessed symbolic graphs only',
            'no discrete state layout or accepted-state handoff audit',
            'no numerical or physical acceptance'],
    }
