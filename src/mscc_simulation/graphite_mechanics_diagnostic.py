"""Single-phase graphite-mechanics migration diagnostics for historical Track E2.

This module records a mechanics assumption applied to MJ1, not its actual
NMC811/Gr–SiOx negative-electrode composition. E2 and Direction A are frozen
historical diagnostics; registered geometry/OCP and 7D prior bounds are
preserved. All helpers are explicit opt-in diagnostic tools.
"""

from __future__ import annotations

from collections.abc import MutableMapping
import json
import math
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import pybamm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SPLIT_CONFIG_PATH = PROJECT_ROOT / "configs" / "internal" / "sbi_0p1c_real_split.json"

_B0_LOG10: tuple[float, ...] = (
    -17.0,
    -4.522879,
    -5.60206,
    -8.60206,
    -8.0,
    -8.0,
    -20.0,
)
_R07_LOG10: tuple[float, ...] = (
    -17.0,
    -4.522879,
    -4.60206,
    -8.60206,
    -8.0,
    -8.0,
    -20.0,
)
_B0_BETA_N_M6P56_LOG10: tuple[float, ...] = (
    -17.0,
    -4.522879,
    -5.60206,
    -8.60206,
    -8.0,
    -6.56,
    -20.0,
)

_ACTIONS_BY_CODE: dict[str, tuple[float, float, float, float]] = {
    "M": (0.5, 0.5, 0.5, 0.5),
    "D": (2.0, 2.0, 0.5, 0.5),
    "H": (2.0, 2.0, 1.5, 0.5),
}

_ANCHORS_BY_CODE: dict[str, dict[str, Any]] = {
    "A": {
        "anchor": "cell_9_rpt_200_300",
        "cell_id": 9,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
    },
    "B": {
        "anchor": "cell_17_rpt_400_500",
        "cell_id": 17,
        "start_rpt_cycle": 400,
        "end_rpt_cycle": 500,
    },
    "C": {
        "anchor": "cell_23_rpt_200_300",
        "cell_id": 23,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
    },
}


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def build_graphite_lam_diagnostic_spec(
    mode: Literal["asymmetric_stress", "stress_and_reaction"],
    *,
    beta_n_log10: float = -6.56,
    reaction_factor_m3_mol: float = 1.5e-5,
) -> dict[str, Any]:
    """Return PyBaMM 26.4.3 overrides for the single-phase graphite LAM assumption."""
    if mode not in ("asymmetric_stress", "stress_and_reaction"):
        raise ValueError(
            f"unsupported graphite LAM diagnostic mode {mode!r}; "
            "expected 'asymmetric_stress' or 'stress_and_reaction'"
        )
    log10_val = _finite_real(beta_n_log10, "beta_n_log10")
    beta_n = 10.0**log10_val
    if not math.isfinite(beta_n) or beta_n <= 0.0:
        raise ValueError("beta_n_log10 must map to a positive finite rate [s-1]")
    reaction_factor = _finite_real(reaction_factor_m3_mol, "reaction_factor_m3_mol")
    if reaction_factor <= 0.0:
        raise ValueError("reaction_factor_m3_mol must be positive")

    if mode == "asymmetric_stress":
        return {
            "mode": mode,
            "anode_chemistry": "pure_graphite",
            "model_option_overrides": {
                "loss of active material": ("asymmetric stress-driven", "stress-driven"),
            },
            "parameter_updates": {
                "Negative electrode LAM constant proportional term (compressive) [s-1]": beta_n,
                "Negative electrode LAM constant proportional term (tensile) [s-1]": beta_n,
            },
            "beta_n_log10": log10_val,
            "beta_n_s_inv": beta_n,
        }

    return {
        "mode": mode,
        "anode_chemistry": "pure_graphite",
        "model_option_overrides": {
            "loss of active material": ("stress and reaction-driven", "stress-driven"),
        },
        "parameter_updates": {
            "Negative electrode reaction-driven LAM factor [m3.mol-1]": reaction_factor,
            "Negative electrode LAM constant proportional term [s-1]": beta_n,
        },
        "beta_n_log10": log10_val,
        "beta_n_s_inv": beta_n,
        "reaction_factor_m3_mol": reaction_factor,
    }


class GraphiteVolumeStressCrackPropagation(pybamm.particle_mechanics.CrackPropagation):
    """Single-phase graphite swelling-and-cracking submodel with volume-strain stress.

    Computes surface tangential stress from ``E / (3*(1-nu)) * (<v(theta)>_R - v(theta_surf))``
    while keeping radial surface stress zero and preserving all existing states, parameters,
    and positive-electrode ``swelling only`` mechanics.
    """

    def __init__(
        self,
        param: Any,
        domain: str | dict[str, str],
        x_average: bool,
        options: Any,
        phase: str = "primary",
        *,
        volume_change_mode: Literal["linear", "ai2020", "custom"] = "linear",
        volume_change_callable: Any = None,
        volume_change_reference_sto: float = 0.0,
    ) -> None:
        if volume_change_mode not in ("linear", "ai2020", "custom"):
            raise ValueError(
                f"unsupported volume_change_mode {volume_change_mode!r}; expected 'linear', 'ai2020', or 'custom'"
            )
        if volume_change_mode == "custom" and not callable(volume_change_callable):
            raise ValueError("custom volume_change_mode requires volume_change_callable")
        if volume_change_mode != "custom" and volume_change_callable is not None:
            raise ValueError("volume_change_callable is only valid for custom volume_change_mode")
        reference_sto = _finite_real(volume_change_reference_sto, "volume_change_reference_sto")
        if not 0.0 <= reference_sto <= 1.0:
            raise ValueError("volume_change_reference_sto must be in [0, 1]")
        self.volume_change_mode = volume_change_mode
        self.volume_change_callable = volume_change_callable
        self.volume_change_reference_sto = reference_sto
        super().__init__(param, domain, x_average, options, phase=phase)

    def _extract_mechanical_variables(self, variables: dict[str, pybamm.Symbol]) -> dict[str, Any]:
        mech_vars = super()._extract_mechanical_variables(variables)
        domain, Domain = self.domain_Domain
        phase_name = self.phase_name
        phase_param = self.phase_param
        sto = variables[f"{Domain} {phase_name}particle concentration"]
        sto_surf = variables[f"{Domain} {phase_name}particle surface concentration"]
        if self.volume_change_mode == "custom":
            def relative_volume_change(sto_value: pybamm.Symbol) -> pybamm.Symbol:
                return self.volume_change_callable(sto_value) - self.volume_change_callable(
                    pybamm.Scalar(self.volume_change_reference_sto)
                )

            sto_ref = phase_param.c_0 / phase_param.c_max
            v_rav = pybamm.r_average(relative_volume_change(sto))
            v_surf = relative_volume_change(sto_surf)
            v_ref = relative_volume_change(sto_ref)
            mech_vars["v_ref"] = v_ref
        elif self.volume_change_mode == "linear":
            T = pybamm.PrimaryBroadcast(
                variables[f"{Domain} electrode temperature [K]"],
                [f"{domain} {phase_name}particle"],
            )
            T_surf = variables[f"{Domain} electrode temperature [K]"]
            Omega_r = phase_param.Omega(sto, T)
            Omega_surf = phase_param.Omega(sto_surf, T_surf)
            v_rav = pybamm.r_average(Omega_r * phase_param.c_max * sto)
            v_surf = Omega_surf * phase_param.c_max * sto_surf
        else:
            from pybamm.input.parameters.lithium_ion.OKane2022 import (
                graphite_volume_change_Ai2020,
            )

            v_rav = pybamm.r_average(graphite_volume_change_Ai2020(sto))
            v_surf = graphite_volume_change_Ai2020(sto_surf)
        mech_vars["v_rav"] = v_rav
        mech_vars["v_surf"] = v_surf
        return mech_vars

    def _compute_stress_and_displacement(
        self, mech_vars: dict[str, Any]
    ) -> dict[str, pybamm.Symbol]:
        if self.volume_change_mode == "custom":
            stress_t_surf = (
                mech_vars["E"]
                * (mech_vars["v_rav"] - mech_vars["v_surf"])
                / self.STRESS_GEOMETRIC_FACTOR
                / (1.0 - mech_vars["nu"])
            )
            stress_r_surf = pybamm.Scalar(0)
            disp_surf = (
                mech_vars["R"]
                * (mech_vars["v_rav"] - mech_vars["v_ref"])
                / self.DISPLACEMENT_GEOMETRIC_FACTOR
            )
            return {
                "stress_r_surf": stress_r_surf,
                "stress_t_surf": stress_t_surf,
                "disp_surf": disp_surf,
                "stress_r_surf_av": pybamm.x_average(stress_r_surf),
                "stress_t_surf_av": pybamm.x_average(stress_t_surf),
                "disp_surf_av": pybamm.x_average(disp_surf),
                "electrode_thickness_change": mech_vars["electrode_thickness_change"],
            }
        stress_disp = super()._compute_stress_and_displacement(mech_vars)
        stress_t_surf = (
            mech_vars["E"]
            * (mech_vars["v_rav"] - mech_vars["v_surf"])
            / self.STRESS_GEOMETRIC_FACTOR
            / (1.0 - mech_vars["nu"])
        )
        stress_disp["stress_t_surf"] = stress_t_surf
        stress_disp["stress_t_surf_av"] = pybamm.x_average(stress_t_surf)
        return stress_disp


def install_graphite_volume_stress_submodel(
    model: Any,
    *,
    volume_change_mode: Literal["linear", "ai2020", "custom"],
    volume_change_callable: Any = None,
    volume_change_reference_sto: float = 0.0,
) -> GraphiteVolumeStressCrackPropagation:
    """Replace only negative ``swelling and cracking`` mechanics on an unbuilt DFN model."""
    if pybamm.__version__ != "26.4.3":
        raise ValueError("graphite volume-stress submodel requires PyBaMM 26.4.3")
    if volume_change_mode not in ("linear", "ai2020", "custom"):
        raise ValueError(
            f"unsupported volume_change_mode {volume_change_mode!r}; expected 'linear', 'ai2020', or 'custom'"
        )
    if volume_change_mode == "custom" and not callable(volume_change_callable):
        raise ValueError("custom volume_change_mode requires volume_change_callable")
    if volume_change_mode != "custom" and volume_change_callable is not None:
        raise ValueError("volume_change_callable is only valid for custom volume_change_mode")
    reference_sto = _finite_real(volume_change_reference_sto, "volume_change_reference_sto")
    if not 0.0 <= reference_sto <= 1.0:
        raise ValueError("volume_change_reference_sto must be in [0, 1]")
    if (
        getattr(model, "_built", None) is not False
        or getattr(model, "is_discretised", False)
        or getattr(model, "is_processed", False)
        or getattr(model, "_variables_processed", False)
        or getattr(model, "is_parameterised", False)
    ):
        raise ValueError(
            "graphite volume-stress replacement requires an unbuilt, undiscretised, unprocessed model"
        )
    submodels = getattr(model, "submodels", None)
    if not isinstance(submodels, MutableMapping):
        raise ValueError("model.submodels must be a mutable mapping")

    options = getattr(model, "options", None)
    if options is None:
        raise ValueError("model.options is required")
    try:
        if (
            options["working electrode"] != "both"
            or options.negative["particle phases"] != "1"
            or options.negative["particle size"] != "single"
            or options.positive["particle phases"] != "1"
            or options.positive["particle size"] != "single"
            or options.negative["particle mechanics"] != "swelling and cracking"
            or options.positive["particle mechanics"] != "swelling only"
        ):
            raise ValueError(
                "graphite volume-stress diagnostic requires a single-phase full cell with "
                "negative 'swelling and cracking' and positive 'swelling only'"
            )
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("incomplete BatteryModelOptions for graphite volume-stress") from exc

    neg_key = "negative primaryparticle mechanics"
    pos_key = "positive primaryparticle mechanics"
    neg_original = submodels.get(neg_key)
    pos_original = submodels.get(pos_key)
    if type(neg_original) is not pybamm.particle_mechanics.CrackPropagation:
        raise ValueError(
            f"replacement targets native CrackPropagation at {neg_key!r}, got {type(neg_original)!r}"
        )
    if getattr(neg_original, "x_average", None) is not False:
        raise ValueError("graphite volume-stress diagnostic is limited to DFN (x_average=False)")
    if type(pos_original) is not pybamm.particle_mechanics.SwellingOnly:
        raise ValueError(
            f"positive mechanics must remain native SwellingOnly at {pos_key!r}"
        )
    if neg_original.param is not model.param or neg_original.options is not model.options:
        raise ValueError("negative mechanics submodel must share the model param and options")

    replacement = GraphiteVolumeStressCrackPropagation(
        model.param,
        neg_original.domain,
        neg_original.x_average,
        model.options,
        phase=neg_original.phase,
        volume_change_mode=volume_change_mode,
        volume_change_callable=volume_change_callable,
        volume_change_reference_sto=reference_sto,
    )
    submodels[neg_key] = replacement
    return replacement


def _development_cell_ids() -> set[int]:
    payload = json.loads(_SPLIT_CONFIG_PATH.read_text(encoding="utf-8"))
    cell_ids = payload["cell_ids"]
    dev = {int(c) for c in cell_ids["development"]}
    val = {int(c) for c in cell_ids["validation"]}
    test = {int(c) for c in cell_ids["test"]}
    if dev & val or dev & test:
        raise ValueError("development split overlaps validation or test split")
    return dev


def build_e2_task_specs() -> list[dict[str, Any]]:
    """Return the frozen 24 Track E2 single-phase graphite-assumption tasks."""
    from identification_7d.prior import is_outside_registered_li2025_7d_prior

    dev_cells = _development_cell_ids()
    specs: list[dict[str, Any]] = []

    def add_task(
        *,
        subgroup: str,
        anchor_code: str,
        action_code: str,
        theta_label: str,
        theta_log10: tuple[float, ...],
        metal_porosity_lambda: float,
        lam_mode: str = "stress_driven",
        volume_change_mode: str = "linear",
        lam_spec: dict[str, Any] | None = None,
    ) -> None:
        anchor_info = _ANCHORS_BY_CODE[anchor_code]
        cell_id = int(anchor_info["cell_id"])
        if cell_id not in dev_cells:
            raise ValueError(f"Track E2 cell {cell_id} is not in the development split")
        lam = _finite_real(metal_porosity_lambda, "metal_porosity_lambda")
        outside = is_outside_registered_li2025_7d_prior(theta_log10)
        lam_tag = "lam0" if lam == 0.0 else "lam1"
        task_id = (
            f"e2_{subgroup}_{anchor_code}_{action_code}_{lam_tag}_{theta_label}_{lam_mode}_{volume_change_mode}"
        )
        specs.append(
            {
                "task_index": len(specs),
                "task_id": task_id,
                "track": "E2",
                "subgroup": subgroup,
                "anchor_code": anchor_code,
                "anchor": anchor_info["anchor"],
                "cell_id": cell_id,
                "start_rpt_cycle": int(anchor_info["start_rpt_cycle"]),
                "end_rpt_cycle": int(anchor_info["end_rpt_cycle"]),
                "cell_split": "development",
                "development_only": True,
                "action_code": action_code,
                "action": list(_ACTIONS_BY_CODE[action_code]),
                "theta_label": theta_label,
                "theta_log10": [float(v) for v in theta_log10],
                "outside_registered_li2025_prior": outside,
                "metal_porosity_lambda": lam,
                "lam_mode": lam_mode,
                "volume_change_mode": volume_change_mode,
                "model_option_overrides": (
                    dict(lam_spec["model_option_overrides"]) if lam_spec is not None else {}
                ),
                "parameter_updates": (
                    dict(lam_spec["parameter_updates"]) if lam_spec is not None else {}
                ),
                "anode_chemistry": "pure_graphite",
                "parameter_truth_available": False,
                "verdict_emitted": False,
                "output_subdir": task_id,
            }
        )

    # 12 items: {A, B} x {M, D, H} x lambda=0 x {B0, r07}
    for anchor_code in ("A", "B"):
        for action_code in ("M", "D", "H"):
            for theta_label, theta_vec in (("B0", _B0_LOG10), ("r07", _R07_LOG10)):
                add_task(
                    subgroup="lambda0_ab_cross",
                    anchor_code=anchor_code,
                    action_code=action_code,
                    theta_label=theta_label,
                    theta_log10=theta_vec,
                    metal_porosity_lambda=0.0,
                )

    # 4 items: missing r07, lambda=1 crosses (A/D, A/H, B/M, B/H); A/M and B/D reuse C1-B
    for anchor_code, action_code in (("A", "D"), ("A", "H"), ("B", "M"), ("B", "H")):
        add_task(
            subgroup="r07_lambda1_fill",
            anchor_code=anchor_code,
            action_code=action_code,
            theta_label="r07",
            theta_log10=_R07_LOG10,
            metal_porosity_lambda=1.0,
        )

    # 6 items: B x {M, D, H} x {asymmetric_stress, stress_and_reaction}
    for action_code in ("M", "D", "H"):
        for lam_mode in ("asymmetric_stress", "stress_and_reaction"):
            lam_spec = build_graphite_lam_diagnostic_spec(lam_mode, beta_n_log10=-6.56)
            add_task(
                subgroup="graphite_lam_mode",
                anchor_code="B",
                action_code=action_code,
                theta_label="B0_betan_m6p56",
                theta_log10=_B0_BETA_N_M6P56_LOG10,
                metal_porosity_lambda=1.0,
                lam_mode=lam_mode,
                volume_change_mode="linear",
                lam_spec=lam_spec,
            )

    # 1 item: B/D x ai2020 single-phase graphite stress feedback (beta_n=-6.56, beta_p=-8, lambda=1)
    add_task(
        subgroup="graphite_ai2020_stress",
        anchor_code="B",
        action_code="D",
        theta_label="B0_betan_m6p56",
        theta_log10=_B0_BETA_N_M6P56_LOG10,
        metal_porosity_lambda=1.0,
        lam_mode="stress_driven",
        volume_change_mode="ai2020",
    )

    # 1 item: C/H x B0 x lambda=0
    add_task(
        subgroup="lambda0_c_anchor",
        anchor_code="C",
        action_code="H",
        theta_label="B0",
        theta_log10=_B0_LOG10,
        metal_porosity_lambda=0.0,
    )

    if len(specs) != 24:
        raise AssertionError(f"expected 24 E2 task specs, built {len(specs)}")
    return specs


DIRECTION_A_BETA_N_GRID: tuple[float, ...] = (-6.56, -6.2, -6.0, -5.8)
DIRECTION_A_RESERVOIR_UL_GRID: tuple[float, ...] = (0.0, 25.0, 50.0)
DIRECTION_A_REUSED_E2_BASELINE_IDS: dict[str, str] = {
    action_code: (
        f"e2_graphite_lam_mode_B_{action_code}_lam1_B0_betan_m6p56_asymmetric_stress_linear"
    )
    for action_code in ("M", "D", "H")
}


def build_direction_a_task_specs() -> list[dict[str, Any]]:
    """Return the 33 frozen Direction A single-phase graphite-assumption tasks.

    Full pre-registered grid: Anchor B (cell_17, RPT400->500) x {M, D, H}
    x beta_n in {-6.56, -6.2, -6.0, -5.8} x extra_external_reservoir_ul in {0, 25, 50}.
    The 3 items at (beta_n=-6.56, reservoir=0 uL) already exist in Track E2 and are excluded.
    """
    from identification_7d.prior import is_outside_registered_li2025_7d_prior

    dev_cells = _development_cell_ids()
    anchor_info = _ANCHORS_BY_CODE["B"]
    cell_id = int(anchor_info["cell_id"])
    if cell_id not in dev_cells:
        raise ValueError(f"Direction A cell {cell_id} is not in the development split")

    specs: list[dict[str, Any]] = []
    for beta_n in DIRECTION_A_BETA_N_GRID:
        bn_tag = f"m{abs(beta_n):g}".replace(".", "p")
        theta_vec = tuple(
            float(beta_n) if idx == 5 else val for idx, val in enumerate(_B0_LOG10)
        )
        outside = is_outside_registered_li2025_7d_prior(theta_vec)
        lam_spec = build_graphite_lam_diagnostic_spec(
            "asymmetric_stress", beta_n_log10=beta_n
        )
        for reservoir_ul in DIRECTION_A_RESERVOIR_UL_GRID:
            if math.isclose(beta_n, -6.56, rel_tol=0.0, abs_tol=1e-12) and reservoir_ul == 0.0:
                continue
            for action_code in ("M", "D", "H"):
                task_id = f"dirA_B_{action_code}_bn{bn_tag}_r{int(reservoir_ul)}_asym_stress"
                specs.append(
                    {
                        "task_index": len(specs),
                        "task_id": task_id,
                        "track": "direction_a_asym_stress_reservoir",
                        "subgroup": "direction_a_asym_stress_reservoir",
                        "anchor_code": "B",
                        "anchor": anchor_info["anchor"],
                        "cell_id": cell_id,
                        "start_rpt_cycle": int(anchor_info["start_rpt_cycle"]),
                        "end_rpt_cycle": int(anchor_info["end_rpt_cycle"]),
                        "cell_split": "development",
                        "development_only": True,
                        "action_code": action_code,
                        "action": list(_ACTIONS_BY_CODE[action_code]),
                        "beta_n_log10": float(beta_n),
                        "extra_external_reservoir_ul": float(reservoir_ul),
                        "theta_label": f"B0_betan_{bn_tag}",
                        "theta_log10": [float(v) for v in theta_vec],
                        "outside_registered_li2025_prior": outside,
                        "metal_porosity_lambda": 1.0,
                        "lam_mode": "asymmetric_stress",
                        "volume_change_mode": "linear",
                        "model_option_overrides": dict(lam_spec["model_option_overrides"]),
                        "parameter_updates": dict(lam_spec["parameter_updates"]),
                        "anode_chemistry": "pure_graphite",
                        "parameter_truth_available": False,
                        "verdict_emitted": False,
                        "output_subdir": task_id,
                    }
                )
    if len(specs) != 33:
        raise AssertionError(f"expected 33 Direction A task specs, built {len(specs)}")
    return specs
