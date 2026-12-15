"""Minimal coupled twin-branch MJ1 7D DFN pilot for Issue #37.

Each branch reuses the registered accessible-domain 7D DFN with a fixed
fraction F_i and an InputParameter current.  Two branches are coupled through
their main terminal current inputs by common terminal voltage and total current
constraints in a single CasADi/IDAKLU DAE system.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from configs.cell_specs.lg_mj1_spec import AREA as MJ1_AREA
from cccv_simulation.equation_diagnostic import apply_diagnostic_parameter_overrides
from cccv_simulation.spatial_average import corrected_spatial_averages
from cccv_simulation.step_runtime_cache import remap_solution_to_discretised_y0
from cccv_simulation.wetted_domain import build_joule_mj1_wetted_domain_dfn
from cccv_simulation.wetted_domain_forward import build_registered_idaklu_solver


FRACTION_INPUT = "Joule MJ1 accessible electrode domain fraction"
CURRENT_INPUT = "branch_current_A"
LAM_PARAMETER = "Negative electrode LAM constant proportional term [s-1]"
FRACTION_NAME = FRACTION_INPUT
DIAGNOSTIC_VARIABLES = (
    "Terminal voltage [V]",
    "Negative electrode active material volume fraction",
    "Negative electrode porosity",
    "Loss of lithium to negative SEI [mol]",
    "Loss of lithium to negative lithium plating [mol]",
    "Loss of lithium due to loss of active material in negative electrode [mol]",
    "Loss of lithium to negative SEI on cracks [mol]",
    "Negative lithium plating concentration [mol.m-3]",
    "Negative dead lithium concentration [mol.m-3]",
    "X-averaged negative electrode potential [V]",
    "X-averaged negative electrode lithium plating reaction overpotential [V]",
    "Negative electrode stoichiometry",
    "Total lithium in electrolyte [mol]",
    "Total lithium [mol]",
    "Total lithium lost [mol]",
    "Total lithium in negative electrode [mol]",
    "Total lithium in positive electrode [mol]",
    "Negative electrode porosity times concentration [mol.m-3]",
    "Separator porosity",
    "Positive electrode porosity",
    "X-averaged negative electrode interfacial current density [A.m-2]",
    "X-averaged negative electrode total volumetric interfacial current density [A.m-3]",
    "Volume-averaged negative SEI thickness [m]",
    "X-averaged negative electrode porosity",
    "X-averaged separator porosity",
    "X-averaged positive electrode porosity",
    "Total lithium lost to side reactions [mol]",
    "Loss of lithium due to loss of active material in positive electrode [mol]",
    "X-averaged negative lithium plating concentration [mol.m-3]",
    "X-averaged negative dead lithium concentration [mol.m-3]",
    "X-averaged negative SEI concentration [mol.m-3]",
    "X-averaged negative SEI on cracks concentration [mol.m-3]",
    "Positive electrode active material volume fraction",
    "R-averaged negative particle concentration [mol.m-3]",
    "R-averaged positive particle concentration [mol.m-3]",
)


def build_cell_runtime_components(
    checkpoint: Any, *, protocol_history: str, data_root: Path, repo_root: Path
) -> dict[str, Any]:
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020
    from cccv_simulation.composite_anode_mechanics import FROZEN_GR_SIOX_MODE_NAME
    from cccv_simulation.config import load_p2d_runtime_config
    from cccv_simulation.endpoint_target import (
        DEFAULT_PRIOR_CONFIG,
        DEFAULT_SIMULATION_CONFIG,
        _build_cell_rpt_11d_draw_from_coords,
    )
    from cccv_simulation.equation_diagnostic import EquationDiagnosticSpec
    from data_processing.mj1_raw_qv import load_config as load_prior_config
    from identification_11d.endpoint_sbi import decode_endpoint_11d_candidate
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        build_endpoint_fixed_parameter_candidate,
        build_joule_mj1_7d_fixed_parameter_candidate,
    )

    provenance = dict(checkpoint.provenance)
    cell_id = int(provenance["cell_id"])
    rpt_cycle = int(provenance["rpt_cycle"])
    coords_11d = np.asarray(provenance["sampling_coordinates_11d"], dtype=np.float64)
    seven_d = tuple(float(v) for v in checkpoint.seven_d_log10_values)
    prior_cfg = load_prior_config(Path(repo_root) / DEFAULT_PRIOR_CONFIG)
    sim_cfg, base_cfg, domain_cfg, _ = load_p2d_runtime_config(
        Path(repo_root) / DEFAULT_SIMULATION_CONFIG, root=Path(repo_root)
    )
    solver_cfg = dict(sim_cfg["solver"])
    mech_state = RPT100MechanisticInitialState(
        **base_cfg["mechanistic_state"]["values"],
        source_status=base_cfg["mechanistic_state"]["source_status"],
        field_provenance=base_cfg["mechanistic_state"]["field_provenance"],
    )
    res_state = RPT100ReservoirState(
        **base_cfg["reservoir_state"]["values"],
        source_status=base_cfg["reservoir_state"]["source_status"],
        field_provenance=base_cfg["reservoir_state"]["field_provenance"],
    )
    eleven_d_draw = _build_cell_rpt_11d_draw_from_coords(
        coords=coords_11d,
        prior_config=prior_cfg,
        cell_id=cell_id,
        rpt_cycle=rpt_cycle,
        protocol_history=protocol_history,
        summary_meta={"eleven_d_source": "issue37_shared_checkpoint"},
    )
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            function=graphite_volume_change_Ai2020,
            source_reference="PyBaMM OKane2022 Ai2020",
            status="source_transfer_hypothesis",
            rationale=str(
                sim_cfg.get(
                    "negative_volume_change_function",
                    "PyBaMM26.4.3_OKane2022_graphite_volume_change_Ai2020_transfer_hypothesis",
                )
            ),
        )
    }
    base_candidate = build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=eleven_d_draw,
        mechanistic_state=mech_state,
        reservoir_state=res_state,
        seven_d_log10_values=seven_d,
        seven_d_role="native_checkpoint_preserved",
        plating_state_scale_mol_m3=base_cfg["plating_state_scale_mol_m3"],
        function_overrides=function_overrides,
    )
    decoded = decode_endpoint_11d_candidate(coords_11d, prior_config=prior_cfg)
    candidate = build_endpoint_fixed_parameter_candidate(
        source_parameter_values=base_candidate.parameter_values,
        sampling_parameter_names=decoded.parameter_names,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        seven_d_log10_values=seven_d,
        seven_d_role="explicit_prior_draw",
        sei_reference_thickness_m=float(checkpoint.sei_reference_thickness_m),
    )
    equation_diagnostic = EquationDiagnosticSpec(
        track="joule_mj1_frozen_composite_mechanics",
        candidate_id=FROZEN_GR_SIOX_MODE_NAME,
        graphite_volume_stress_mode=FROZEN_GR_SIOX_MODE_NAME,
    )
    return {
        "cell_id": cell_id,
        "rpt_cycle": rpt_cycle,
        "candidate": candidate,
        "protocol_history": protocol_history,
        "var_pts": dict(solver_cfg["var_pts"]),
        "solver_cfg": solver_cfg,
        "equation_diagnostic": equation_diagnostic,
        "seven_d": seven_d,
        "coords_11d": coords_11d,
        "amount_tolerance_mol": float(domain_cfg["amount_tolerance_mol"]),
        "volume_tolerance_m3": float(domain_cfg["volume_tolerance_m3"]),
        "ec_partial_molar_volume_m3_mol": float(domain_cfg["ec_partial_molar_volume_m3_mol"]),
    }


def _ordered_input_vector(branch: Mapping[str, Any], current_expr: Any, fraction: float) -> Any:
    import casadi as ca

    values = []
    for name in branch["input_order"]:
        if name == CURRENT_INPUT:
            values.append(current_expr)
        elif name == FRACTION_INPUT:
            values.append(fraction)
        else:
            raise ValueError(f"unexpected branch input {name!r}")
    return ca.vertcat(*values)


@dataclass
class BranchModel:
    name: str
    fraction: float
    parameter_values: Any
    built_model: Any
    input_order: tuple[str, ...]
    rhs_alg_fn: Any
    voltage_fn: Any
    voltage_dy_fn: Any
    voltage_dp_fn: Any
    diagnostic_fns: dict[str, Any]
    lam_value: float
    state_dim: int = 180
    len_rhs: int = 152
    len_alg: int = 28


def build_branch_model(
    *,
    name: str,
    parameter_values: Any,
    fraction: float,
    equation_diagnostic: Any,
    var_pts: Mapping[str, int],
    solver_cfg: Mapping[str, Any],
    data_root: Path | None = None,
    repo_root: Path | None = None,
) -> BranchModel:
    import casadi as ca
    import pybamm

    values = parameter_values.copy()
    values.update({"Current function [A]": pybamm.InputParameter(CURRENT_INPUT)}, check_already_exists=False)
    if equation_diagnostic is not None:
        values = apply_diagnostic_parameter_overrides(values, equation_diagnostic)
    model_kwargs = {}
    if equation_diagnostic is not None:
        model_kwargs = {
            "positive_current_candidate": True,
            "material_volume_porosity_candidate": True,
            "model_option_overrides": equation_diagnostic.model_option_overrides,
            "submodel_hook": equation_diagnostic.submodel_hook,
            "metal_porosity_lambda": equation_diagnostic.metal_porosity_lambda,
            "metal_porosity_reference_profile": equation_diagnostic.metal_porosity_reference_profile,
        }
    else:
        model_kwargs = {
            "positive_current_candidate": True,
            "material_volume_porosity_candidate": True,
        }
    with corrected_spatial_averages():
        model = build_joule_mj1_wetted_domain_dfn(**model_kwargs)
        solver = build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )
        outputs = ["Terminal voltage [V]", *DIAGNOSTIC_VARIABLES]
        outputs = list(dict.fromkeys(outputs))
        solver.output_variables = outputs
        simulation = pybamm.Simulation(model, parameter_values=values, solver=solver, var_pts=dict(var_pts))
        setup_inputs = {
            CURRENT_INPUT: -1.75,
            FRACTION_INPUT: float(fraction),
        }
        simulation.build(inputs=setup_inputs)
        built_model = simulation.built_model
        solver.set_up(built_model, inputs=setup_inputs)

    order = tuple(str(item) for item in built_model.required_input_parameters)
    # The processed order follows setup_inputs order in this call path; record ours explicitly.
    order = tuple(setup_inputs.keys())
    safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in name)
    t_sym = ca.MX.sym("t")
    y_sym = ca.MX.sym("y", built_model.len_rhs_and_alg)
    i_sym = ca.MX.sym("branch_current")
    f_sym = ca.MX.sym("branch_fraction")
    p_vec = _ordered_input_vector({"input_order": order}, i_sym, f_sym)
    rhs_expr = built_model.rhs_algebraic_eval(t_sym, y_sym, p_vec)
    rhs_fn = ca.Function(
        f"{safe_name}_rhs_alg", [t_sym, y_sym, i_sym, f_sym], [rhs_expr]
    )
    voltage_raw = solver.computed_var_fcns["Terminal voltage [V]"]
    voltage_expr = voltage_raw(t_sym, y_sym, p_vec)
    voltage_fn = ca.Function(
        f"{safe_name}_voltage", [t_sym, y_sym, i_sym, f_sym], [voltage_expr]
    )
    voltage_dy_fn = ca.Function(
        f"{safe_name}_voltage_dy",
        [t_sym, y_sym, i_sym, f_sym],
        [ca.jacobian(voltage_expr, y_sym)],
    )
    voltage_dp_fn = ca.Function(
        f"{safe_name}_voltage_dp",
        [t_sym, y_sym, i_sym, f_sym],
        [ca.jacobian(voltage_expr, i_sym)],
    )
    diagnostic_fns = {}
    for var_name in DIAGNOSTIC_VARIABLES:
        raw = solver.computed_var_fcns.get(var_name)
        if raw is None:
            continue
        diagnostic_fns[var_name] = ca.Function(
            f"{safe_name}_diag_{len(diagnostic_fns)}",
            [t_sym, y_sym, i_sym, f_sym],
            [raw(t_sym, y_sym, p_vec)],
        )
    lam_value = float(values[LAM_PARAMETER])
    return BranchModel(
        name=name,
        fraction=float(fraction),
        parameter_values=values,
        built_model=built_model,
        input_order=order,
        rhs_alg_fn=rhs_fn,
        voltage_fn=voltage_fn,
        voltage_dy_fn=voltage_dy_fn,
        voltage_dp_fn=voltage_dp_fn,
        diagnostic_fns=diagnostic_fns,
        lam_value=lam_value,
    )


class CoupledSystem:
    """Single DAE assembled from N branch DFNs with shared electrical node."""

    def __init__(
        self,
        branches: Sequence[BranchModel],
        *,
        solver_cfg: Mapping[str, Any],
        mode: str,
        direction: str,
        weights: Sequence[float] | None = None,
        fractions: Sequence[float] | None = None,
        contact_resistances: Sequence[float] | None = None,
        area_weights: Sequence[float] | None = None,
    ):
        import casadi as ca
        import pybammsolvers.idaklu as idaklu

        if mode not in ("CC", "CV"):
            raise ValueError("mode must be CC or CV")
        if direction not in ("charge", "discharge"):
            raise ValueError("direction must be charge or discharge")
        if len(branches) not in (1, 2):
            raise ValueError("CoupledSystem supports one or two branches")
        self.branches = list(branches)
        self.n_branches = len(branches)
        self.mode = mode
        self.direction = direction
        if weights is None:
            fracs = [float(branch.fraction) for branch in self.branches]
            total_frac = sum(fracs)
            self.weights = [value / total_frac for value in fracs]
        else:
            self.weights = [float(w) for w in weights]
        self.contact_resistances = (
            [0.0] * self.n_branches
            if contact_resistances is None
            else [float(v) for v in contact_resistances]
        )
        if len(self.contact_resistances) != self.n_branches:
            raise ValueError("contact resistances must match branch count")
        self.area_weights = (
            [1.0] * self.n_branches
            if area_weights is None
            else [float(v) for v in area_weights]
        )
        if len(self.area_weights) != self.n_branches or any(v <= 0 for v in self.area_weights):
            raise ValueError("area weights must be positive and match branch count")
        self.len_rhs_branch = self.branches[0].len_rhs
        self.len_alg_branch = self.branches[0].len_alg
        self.n_branch_states = self.len_rhs_branch + self.len_alg_branch
        for branch in self.branches:
            if (branch.len_rhs, branch.len_alg) != (self.len_rhs_branch, self.len_alg_branch):
                raise ValueError("branch state dimensions differ")
        self.n_rhs = self.len_rhs_branch * self.n_branches + 1
        self.n_alg = self.len_alg_branch * self.n_branches + self.n_branches
        self.n_states = self.n_rhs + self.n_alg
        self._t = ca.MX.sym("t")
        self._X = ca.MX.sym("X", self.n_rhs)
        self._Z = ca.MX.sym("Z", self.n_alg)
        self._y = ca.vertcat(self._X, self._Z)
        if fractions is None:
            self.fractions = [float(branch.fraction) for branch in self.branches]
        else:
            self.fractions = [float(value) for value in fractions]
            if len(self.fractions) != self.n_branches:
                raise ValueError("fractions must match branch count")
        self.p_dim = 2 + self.n_branches
        self._p = ca.MX.sym("p", self.p_dim)
        self._build_functions(ca)
        self._setup_idaklu(idaklu, solver_cfg, direction)

    def _branch_y(self, index: int) -> Any:
        import casadi as ca

        b = index
        x = self._X[b * self.len_rhs_branch:(b + 1) * self.len_rhs_branch]
        z = self._Z[b * self.len_alg_branch:(b + 1) * self.len_alg_branch]
        return ca.vertcat(x, z)

    def _branch_current(self, index: int) -> Any:
        return self._Z[self.len_alg_branch * self.n_branches + index]

    def _build_functions(self, ca: Any) -> None:
        t = self._t
        X, Z, y, p = self._X, self._Z, self._y, self._p
        p_sp = p[0]
        p_cut = p[1]
        branch_residuals = []
        dfn_voltages = []
        voltages = []
        currents = []
        for index, branch in enumerate(self.branches):
            yb = self._branch_y(index)
            ib = self._branch_current(index)
            fb = p[2 + index]
            currents.append(ib)
            branch_residuals.append(branch.rhs_alg_fn(t, yb, ib, fb))
            dfn_voltage = branch.voltage_fn(t, yb, ib, fb)
            dfn_voltages.append(dfn_voltage)
            contact_drop = (
                ib / (self.area_weights[index] * MJ1_AREA)
            ) * self.contact_resistances[index]
            voltages.append(dfn_voltage - contact_drop)
        rhs_blocks = []
        alg_blocks = []
        for res in branch_residuals:
            rhs_blocks.append(res[: self.len_rhs_branch])
            alg_blocks.append(res[self.len_rhs_branch:])
        total_current = currents[0] if self.n_branches == 1 else currents[0] + currents[1]
        dq = total_current / 3600.0
        derivative = ca.vertcat(*rhs_blocks, dq)
        coupling = []
        if self.mode == "CC":
            if self.n_branches == 1:
                coupling.append(currents[0] - p_sp)
            else:
                coupling.append(voltages[0] - voltages[1])
                coupling.append(currents[0] + currents[1] - p_sp)
        else:
            for voltage in voltages:
                coupling.append(voltage - p_sp)
        algebraic = ca.vertcat(*alg_blocks, *coupling)
        residual = ca.vertcat(derivative, algebraic)
        self.residual_fn = ca.Function("residual", [t, y, p], [residual])
        self.fx_fn = ca.Function("fx", [t, y, p], [derivative])
        self.gz_fn = ca.Function("gz", [t, y, p], [algebraic])
        jac = ca.jacobian(residual, y)
        self.jac_fn = ca.Function("combined_jac", [t, y, p], [jac])
        self.g_jac_fn = ca.Function("g_jac", [t, y, p], [ca.jacobian(algebraic, Z)])
        # Event expression: positive before the relevant cutoff.
        if self.mode == "CC":
            common_v = voltages[0] if self.n_branches == 1 else voltages[0]
            # set externally per phase via direction; build both sign variants
            self.event_charge_fn = ca.Function(
                "event_charge", [t, y, p], [p_cut - common_v]
            )  # V_until - V > 0 before charge cutoff
            self.event_discharge_fn = ca.Function(
                "event_discharge", [t, y, p], [common_v - p_cut]
            )
        else:
            self.event_charge_fn = ca.Function(
                "event_cv_charge", [t, y, p], [(-total_current) - p_cut]
            )
            self.event_discharge_fn = ca.Function(
                "event_cv_discharge", [t, y, p], [total_current - p_cut]
            )
        # Symbolic derivative wrappers for diagnostics.
        self.total_current_fn = ca.Function("total_current", [y], [total_current])
        self.branch_current_fns = [
            ca.Function(f"branch_current_{i}", [y], [currents[i]]) for i in range(self.n_branches)
        ]
        self.branch_voltage_fns = [
            ca.Function(
                f"branch_voltage_{i}",
                [t, y, p],
                [
                    self.branches[i].voltage_fn(
                        t, self._branch_y(i), currents[i], p[2 + i]
                    )
                ],
            )
            for i in range(self.n_branches)
        ]
        self.diag_fns = []
        for index, branch in enumerate(self.branches):
            entry = {}
            for name, fn in branch.diagnostic_fns.items():
                entry[name] = ca.Function(
                    f"diag_{index}_{len(entry)}",
                    [t, y, p],
                    [
                        fn(
                            t,
                            self._branch_y(index),
                            currents[index],
                            p[2 + index],
                        )
                    ],
                )
            self.diag_fns.append(entry)

    def _setup_idaklu(self, idaklu: Any, solver_cfg: Mapping[str, Any], direction: str) -> None:
        import casadi as ca

        solver = build_registered_idaklu_solver(
            rtol=float(solver_cfg["rtol"]),
            atol=float(solver_cfg["atol"]),
            root_tol=float(solver_cfg["registered_algebraic_root_tol"]),
            root_step_tol=float(solver_cfg["registered_algebraic_root_step_tol"]),
        )
        n = self.n_states
        mass_matrix = ca.DM.zeros(n, n)
        for i in range(self.n_rhs):
            mass_matrix[i, i] = 1.0
        t, y, p = self._t, self._y, self._p
        cj = ca.MX.sym("cj")
        jac_res = self.jac_fn(t, y, p)
        jac_times_fn = ca.Function(
            "jac_times_cjmass", [t, y, p, cj], [jac_res - cj * ca.DM(mass_matrix)]
        )
        v_sym = ca.MX.sym("v", n)
        jac_action_fn = ca.Function("jac_action", [t, y, p, v_sym], [jac_res @ v_sym])
        mass_action_fn = ca.Function(
            "mass_action", [v_sym], [ca.densify(ca.DM(mass_matrix) @ v_sym)]
        )
        event_fn = (
            self.event_charge_fn if direction == "charge" else self.event_discharge_fn
        )
        root_fn = ca.Function("root", [t, y, p], [event_fn(t, y, p)])

        def to_idaklu(fn: Any) -> Any:
            pkl = fn.serialize()
            return idaklu.generate_function(pkl), pkl

        jac_sparsity = jac_times_fn.sparsity_out(0)
        atol_base = float(solver_cfg["atol"])
        atol_vector = np.full(n, atol_base, dtype=float)
        neg_jtot_atol = float(solver_cfg.get("negative_jtot_atol_a_m2", 1e-10))
        for b in range(self.n_branches):
            offset = self.n_rhs + b * self.len_alg_branch
            atol_vector[offset:offset + 5] = neg_jtot_atol
        branch_current_atol = solver_cfg.get("branch_current_atol_a")
        if branch_current_atol is not None:
            branch_current_atol = float(branch_current_atol)
            if not np.isfinite(branch_current_atol) or branch_current_atol <= 0.0:
                raise ValueError("branch_current_atol_a must be positive finite")
            current_offset = self.n_rhs + self.n_branches * self.len_alg_branch
            atol_vector[current_offset:current_offset + self.n_branches] = branch_current_atol
        ids = np.concatenate((np.ones(self.n_rhs), np.zeros(self.n_alg)))
        setup = {
            "number_of_states": n,
            "inputs": self.p_dim,
            "jac_bandwidth_upper": jac_sparsity.bw_upper(),
            "jac_bandwidth_lower": jac_sparsity.bw_lower(),
            "jac_times_cjmass_colptrs": np.array(jac_sparsity.colind(), dtype=np.int64),
            "jac_times_cjmass_rowvals": np.array(jac_sparsity.row(), dtype=np.int64),
            "jac_times_cjmass_nnz": jac_sparsity.nnz(),
            "num_of_events": 1,
            "ids": ids,
            "atol": atol_vector,
            "sensitivity_names": [],
            "number_of_sensitivity_parameters": 0,
            "standard_form_dae": True,
            "output_variables": [],
        }
        compiled = {
            "rhs_algebraic": to_idaklu(self.residual_fn),
            "jac_times_cjmass": to_idaklu(jac_times_fn),
            "jac_rhs_algebraic_action": to_idaklu(jac_action_fn),
            "mass_action": to_idaklu(mass_action_fn),
            "sensfn": to_idaklu(ca.Function("sensfn", [], [])),
            "rootfn": to_idaklu(root_fn),
        }
        for key, (compiled_fn, pkl) in compiled.items():
            setup[key] = compiled_fn
            setup[f"{key}_pkl"] = pkl
        setup["rootfn_casadi"] = root_fn
        options = dict(solver._options)
        setup["solver"] = idaklu.create_casadi_solver_group(
            number_of_states=n,
            number_of_parameters=0,
            rhs_alg=setup["rhs_algebraic"],
            jac_times_cjmass=setup["jac_times_cjmass"],
            jac_times_cjmass_colptrs=setup["jac_times_cjmass_colptrs"],
            jac_times_cjmass_rowvals=setup["jac_times_cjmass_rowvals"],
            jac_times_cjmass_nnz=setup["jac_times_cjmass_nnz"],
            jac_bandwidth_lower=setup["jac_bandwidth_lower"],
            jac_bandwidth_upper=setup["jac_bandwidth_upper"],
            jac_action=setup["jac_rhs_algebraic_action"],
            mass_action=setup["mass_action"],
            sens=setup["sensfn"],
            events=setup["rootfn"],
            number_of_events=setup["num_of_events"],
            rhs_alg_id=setup["ids"],
            atol=setup["atol"],
            rtol=float(solver_cfg["rtol"]),
            inputs=setup["inputs"],
            var_fcns=[],
            dvar_dy_fcns=[],
            dvar_dp_fcns=[],
            options=options,
        )
        self._setup = setup
        self._root_fn = root_fn
        self._direction = direction


    def consistent_algebraic(
        self, X: np.ndarray, Z_guess: np.ndarray, p_values: Sequence[float], *, tol: float = 1e-11, max_iter: int = 25
    ) -> tuple[np.ndarray, dict[str, Any]]:
        Z = np.asarray(Z_guess, dtype=float).reshape(-1).copy()
        p_arr = np.asarray(p_values, dtype=float).reshape(1, self.p_dim)
        def residual(z: np.ndarray) -> np.ndarray:
            y = np.concatenate([X, z]).reshape(-1, 1)
            return np.asarray(self.gz_fn(0.0, y, p_arr), dtype=float).reshape(-1)
        def jacobian(z: np.ndarray) -> np.ndarray:
            y = np.concatenate([X, z]).reshape(-1, 1)
            return np.asarray(self.g_jac_fn(0.0, y, p_arr), dtype=float)
        g = residual(Z)
        history = [float(np.max(np.abs(g)))]
        converged = bool(history[0] <= tol)
        iterations = 0
        for _ in range(max_iter):
            if converged:
                break
            J = jacobian(Z)
            try:
                step = np.linalg.solve(J, -g)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(J, -g, rcond=None)[0]
            if not np.isfinite(step).all():
                break
            # Damped line search only when the full Newton step fails to reduce the residual.
            old_norm = float(np.max(np.abs(g)))
            alpha = 1.0
            accepted = False
            for _ in range(10):
                Z_trial = Z + alpha * step
                g_trial = residual(Z_trial)
                norm = float(np.max(np.abs(g_trial)))
                if norm < old_norm or norm <= tol:
                    Z, g = Z_trial, g_trial
                    accepted = True
                    break
                alpha *= 0.5
            iterations += 1
            history.append(norm if 'norm' in locals() else old_norm)
            if accepted and float(np.max(np.abs(g))) <= tol:
                converged = True
                break
            if not accepted:
                break
        if not converged:
            try:
                from scipy.optimize import root
                result = root(residual, Z, jac=jacobian, method="hybr", tol=tol)
                g2 = residual(result.x)
                if float(np.max(np.abs(g2))) < float(np.max(np.abs(g))):
                    Z, g = result.x, g2
                    history.append(float(np.max(np.abs(g))))
                    converged = bool(float(np.max(np.abs(g))) <= max(tol, 1e-8))
            except Exception:
                pass
        return Z, {
            "converged": bool(converged),
            "max_abs_residual": float(np.max(np.abs(g))) if g.size else 0.0,
            "iterations": iterations,
            "residual_history": history,
        }

    def solve_phase(
        self,
        *,
        X0: np.ndarray,
        Z0: np.ndarray,
        p_values: Sequence[float],
        direction: str,
        max_duration_s: float,
        t_eval: np.ndarray | None = None,
        fractions: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        if len(p_values) != 2:
            raise ValueError("p_values must contain [setpoint, cutoff]")
        fracs = (
            list(self.fractions)
            if fractions is None
            else [float(value) for value in fractions]
        )
        if len(fracs) != self.n_branches:
            raise ValueError("fractions must match branch count")
        full_p = [float(p_values[0]), float(p_values[1]), *fracs]
        Z_guess = np.asarray(Z0, dtype=float).reshape(-1).copy()
        if self.mode == "CC":
            p_sp = float(p_values[0])
            total_w = sum(fracs) if sum(fracs) != 0 else float(self.n_branches)
            for b in range(self.n_branches):
                Z_guess[self.len_alg_branch * self.n_branches + b] = fracs[b] / total_w * p_sp
        Z, ic_info = self.consistent_algebraic(X0, Z_guess, full_p)
        if not ic_info["converged"]:
            raise RuntimeError(f"algebraic consistent initialization failed: {ic_info}")
        inputs = np.asarray(full_p, dtype=float).reshape(1, self.p_dim)
        y0 = np.concatenate([X0, Z]).reshape(1, -1)
        ydot0 = np.zeros_like(y0)
        fx0 = np.asarray(self.fx_fn(0.0, y0.T, inputs), dtype=float).reshape(-1)
        ydot0[0, : self.n_rhs] = fx0
        root_fn = self._root_fn
        if t_eval is None:
            t_eval = np.array([0.0, float(max_duration_s)])
        else:
            t_eval = np.asarray(t_eval, dtype=float)
            if t_eval[0] != 0.0 or t_eval[-1] != float(max_duration_s):
                raise ValueError("t_eval must start at 0 and end at max_duration_s")
        started = time.perf_counter()
        sols = self._setup["solver"].solve(t_eval, None, y0, ydot0, inputs, logger=None)
        wall = time.perf_counter() - started
        sol = sols[0]
        flag = int(sol.flag)
        t = np.asarray(sol.t, dtype=float).reshape(-1)
        y = np.asarray(sol.y, dtype=float).reshape(t.size, self.n_states)
        final_y = y[-1].copy()
        event_values = np.asarray(root_fn(float(t[-1]), final_y, inputs), dtype=float).reshape(-1)
        return {
            "status": "completed" if flag >= 0 else "failed",
            "flag": flag,
            "termination": "event" if flag == 2 else ("final_time" if flag >= 0 else "failure"),
            "event_completed": bool(flag == 2),
            "duration_s": float(t[-1]),
            "wall_time_s": wall,
            "t": t,
            "y": y,
            "final_y": final_y,
            "X0": np.asarray(X0, dtype=float).copy(),
            "Z0": Z.copy(),
            "initial_ic": ic_info,
            "event_values": event_values.tolist(),
            "p_values": [float(v) for v in full_p],
            "fractions": [float(v) for v in fracs],
        }

def map_checkpoint_to_branch_state(
    *,
    checkpoint: Any,
    branch: BranchModel,
    fraction: float,
    handoff_multiplier: float,
) -> np.ndarray:
    inputs = {
        CURRENT_INPUT: 0.0,
        FRACTION_INPUT: float(fraction),
    }
    return remap_solution_to_discretised_y0(
        checkpoint.native_solution,
        branch.built_model,
        electrolyte_multiplier=float(handoff_multiplier),
        inputs=inputs,
    )


def initial_branch_states(
    *,
    checkpoint: Any,
    branches: Sequence[BranchModel],
    target_fractions: Sequence[float],
) -> tuple[list[np.ndarray], dict[str, Any]]:
    handoff = checkpoint.pending_handoff
    multiplier = (handoff.target_liquid_lithium_mol / handoff.source_liquid_lithium_mol) * (
        handoff.source_fraction / handoff.target_fraction
    )
    states = []
    for branch, fraction in zip(branches, target_fractions):
        y0 = map_checkpoint_to_branch_state(
            checkpoint=checkpoint,
            branch=branch,
            fraction=fraction,
            handoff_multiplier=multiplier,
        )
        states.append(y0)
    return states, {
        "electrolyte_multiplier": float(multiplier),
        "source_fraction": float(handoff.source_fraction),
        "target_fraction": float(handoff.target_fraction),
    }


def pack_combined_state(
    branch_states: Sequence[np.ndarray], *, n_rhs_branch: int = 152, n_alg_branch: int = 28, q_ah: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    n_branches = len(branch_states)
    X_parts = []
    Z_parts = []
    for y in branch_states:
        y = np.asarray(y, dtype=float).reshape(-1)
        X_parts.append(y[:n_rhs_branch])
        Z_parts.append(y[n_rhs_branch:n_rhs_branch + n_alg_branch])
    X = np.concatenate([*X_parts, np.array([float(q_ah)])])
    Z = np.concatenate([*Z_parts, np.zeros(n_branches)])
    return X, Z


def unpack_branch_states(
    y: np.ndarray, *, n_branches: int, n_rhs_branch: int = 152, n_alg_branch: int = 28
) -> tuple[list[np.ndarray], float, list[float]]:
    y = np.asarray(y, dtype=float).reshape(-1)
    n_rhs = n_rhs_branch * n_branches + 1
    out = []
    for b in range(n_branches):
        x = y[b * n_rhs_branch:(b + 1) * n_rhs_branch]
        z = y[n_rhs + b * n_alg_branch:n_rhs + (b + 1) * n_alg_branch]
        out.append(np.concatenate([x, z]))
    q_ah = float(y[n_rhs - 1])
    currents = [
        float(y[n_rhs + n_alg_branch * n_branches + b])
        for b in range(n_branches)
    ]
    return out, q_ah, currents
