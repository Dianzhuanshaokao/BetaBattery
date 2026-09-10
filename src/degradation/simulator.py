from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

# Configure path to allow loading custom local parameter sets (like OKane2023) from external/pybamm
project_root = Path(__file__).resolve().parents[2]
external_param_path = project_root / "external" / "pybamm" / "input" / "parameters" / "lithium_ion"

import pybamm
if external_param_path.exists():
    try:
        import pybamm.input.parameters.lithium_ion
        if str(external_param_path) not in pybamm.input.parameters.lithium_ion.__path__:
            pybamm.input.parameters.lithium_ion.__path__.append(str(external_param_path))
    except Exception:
        pass

import numpy as np
import pandas as pd

from .rpt_features import compute_dqdv_curve, compute_soh_pct, features_to_frame, CurveFeatures


def load_parameter_values_helper(parameter_set: str) -> pybamm.ParameterValues:
    if parameter_set in ("OKane2023", "OKane_2023"):
        parameter_set = "OKane2022"
    try:
        params = pybamm.ParameterValues(parameter_set)
    except Exception:
        module_name = f"pybamm.input.parameters.lithium_ion.{parameter_set}"
        module = importlib.import_module(module_name)
        params = pybamm.ParameterValues(module.get_parameter_values())
    
    # Inject missing keys required by PyBaMM 26+ for older parameter sets
    updates = {}
    if "Open-circuit voltage at 100% SOC [V]" not in params:
        updates["Open-circuit voltage at 100% SOC [V]"] = params.get("Upper voltage cut-off [V]", 4.2)
    if "Open-circuit voltage at 0% SOC [V]" not in params:
        updates["Open-circuit voltage at 0% SOC [V]"] = params.get("Lower voltage cut-off [V]", 2.5)
    if "Initial SEI thickness [m]" not in params:
        initial_inner = params.get("Initial inner SEI thickness [m]", 0.0)
        initial_outer = params.get("Initial outer SEI thickness [m]", 0.0)
        updates["Initial SEI thickness [m]"] = initial_inner + initial_outer
    if "Initial SEI on cracks thickness [m]" not in params:
        initial_inner = params.get("Initial inner SEI thickness [m]", 0.0)
        initial_outer = params.get("Initial outer SEI thickness [m]", 0.0)
        updates["Initial SEI on cracks thickness [m]"] = initial_inner + initial_outer
    if "SEI partial molar volume [m3.mol-1]" not in params:
        updates["SEI partial molar volume [m3.mol-1]"] = params.get("Outer SEI partial molar volume [m3.mol-1]", 9.585e-05)
    if "Inner SEI partial molar volume [m3.mol-1]" not in params:
        updates["Inner SEI partial molar volume [m3.mol-1]"] = params.get("SEI partial molar volume [m3.mol-1]", 9.585e-05)
    if "Outer SEI partial molar volume [m3.mol-1]" not in params:
        updates["Outer SEI partial molar volume [m3.mol-1]"] = params.get("SEI partial molar volume [m3.mol-1]", 9.585e-05)
    if "SEI lithium interstitial diffusivity [m2.s-1]" not in params:
        updates["SEI lithium interstitial diffusivity [m2.s-1]"] = params.get("Inner SEI lithium interstitial diffusivity [m2.s-1]", 1e-20)
    if "Inner SEI lithium interstitial diffusivity [m2.s-1]" not in params:
        updates["Inner SEI lithium interstitial diffusivity [m2.s-1]"] = params.get("SEI lithium interstitial diffusivity [m2.s-1]", 1e-20)
    if "Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]" not in params:
        updates["Negative electrode cracking rate factor [m.(Pa.m0.5)-m_cr]"] = 3.9e-20
    if "Negative electrode diffusivity activation energy [J.mol-1]" not in params:
        updates["Negative electrode diffusivity activation energy [J.mol-1]"] = params.get(
            "Negative electrode diffusion activation energy [J.mol-1]", 17800.0
        )
    updates["Total heat transfer coefficient [W.m-2.K-1]"] = 45.0
    updates["Cell cooling surface area [m2]"] = 0.015
    updates["Cell volume [m3]"] = 1.6e-5
    updates["Ambient temperature [K]"] = 298.15
    updates["Initial temperature [K]"] = 298.15

    if updates:
        params.update(updates, check_already_exists=False)
    return params


def _default_model_options() -> Dict[str, Any]:
    return {
        "SEI": "interstitial-diffusion limited",
        "SEI on cracks": "true",
        "lithium plating": "partially reversible",
        "lithium plating porosity change": "true",
        "particle mechanics": ("swelling and cracking", "swelling only"),
        "loss of active material": "stress-driven",
        "contact resistance": "true",
        "SEI film resistance": "distributed",
        "SEI porosity change": "true",
        "thermal": "lumped"
    }


def _default_var_pts() -> Dict[str, int]:
    return {"x_n": 5, "x_s": 3, "x_p": 5, "r_n": 10, "r_p": 10}


def _default_ageing_steps() -> List[str]:
    return [
        "Discharge at 1C until 2.5V",
        "Charge at 1.5C for 0.266667 hours or until 4.2V",
        "Charge at 1.0C for 0.300000 hours or until 4.2V",
        "Charge at 0.5C for 0.200000 hours or until 4.2V",
        "Hold at 4.2V until C/100",
    ]


def _default_rpt_steps() -> List[str]:
    return [
        "Rest for 30 minutes",
        "Charge at 0.1C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 0.1C until 2.5 V",
        "Rest for 30 minutes",
        "Charge at 0.3C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
        "Discharge at 0.3C until 2.5 V",
    ]


def _default_extractors() -> Dict[str, Any]:
    return {
        "capacity_step_index": 4,
        "dcir_rest_step_index": 3,
        "dcir_reference_discharge_step_index": 4,
        "dcir_measure_step_index": 9,
        "power_step_index": 9,
        "low_rate_discharge_step_index": 4,
        "low_rate_charge_step_index": 1,
        "dcir_strategy": "two_rate_50pct_soc",
    }


def _pul_rpt_steps() -> List[str]:
    initial_steps = [
        "Charge at 0.1C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Discharge at 0.1C until 2.5 V",
        "Rest for 30 minutes",
        "Charge at 0.1C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 30 minutes",
    ]
    pul_template = [
        "Discharge at 1C for 30 seconds",
        "Discharge at 1.1C for 10 seconds",
        "Discharge at 1C for 30 seconds",
        "Discharge at 0.9C for 10 seconds",
        "Discharge at 1C for 30 seconds",
        "Discharge at 1.25C for 10 seconds",
        "Discharge at 1C for 30 seconds",
        "Discharge at 0.75C for 10 seconds",
        "Discharge at 1C for 30 seconds",
        "Discharge at 1.5C for 10 seconds",
        "Discharge at 1C for 30 seconds",
        "Discharge at 0.5C for 10 seconds",
    ]
    return initial_steps + pul_template * 15


def _pul_extractors() -> Dict[str, Any]:
    pul_labels = ["1.1C", "0.9C", "1.25C", "0.75C", "1.5C", "0.5C"]
    pulse_pairs = []
    first_pul_step = 7
    steps_per_pul = 12
    for pul_idx in range(15):
        base = first_pul_step + pul_idx * steps_per_pul
        for pulse_idx, label in enumerate(pul_labels):
            baseline_step_index = base + pulse_idx * 2
            pulse_step_index = baseline_step_index + 1
            pulse_pairs.append({
                "label": f"pul{pul_idx + 1:02d}_{label}",
                "baseline_step_index": baseline_step_index,
                "pulse_step_index": pulse_step_index,
            })

    return {
        "capacity_step_index": 2,
        "dcir_rest_step_index": 7,
        "dcir_pulse_step_index": 8,
        "hppc_pulse_step_index": 18,
        "low_rate_discharge_step_index": 2,
        "low_rate_charge_step_index": 4,
        "pulse_pairs": pulse_pairs,
        "dcir_strategy": "middle_pulse",
    }


def _default_bol_steps() -> List[str]:
    bol_cycle = [
        "Charge at 0.2C until 4.2 V",
        "Hold at 4.2 V until C/100",
        "Rest for 2 hours",
        "Discharge at 0.2C until 2.5 V",
        "Rest for 4 hours",
    ]
    return bol_cycle * 5


def _default_bol_extractors(repeats: int = 5) -> Dict[str, Any]:
    final_cycle_offset = max(int(repeats), 1) * 5 - 5
    return {
        "capacity_step_index": final_cycle_offset + 3,
        "dcir_rest_step_index": final_cycle_offset + 2,
        "dcir_pulse_step_index": final_cycle_offset + 3,
        "hppc_pulse_step_index": final_cycle_offset + 3,
        "low_rate_discharge_step_index": final_cycle_offset + 3,
        "low_rate_charge_step_index": final_cycle_offset + 0,
        "pulse_pairs": [],
        "dcir_strategy": "bol_rest_to_0.2c_discharge",
    }


def _load_rpt_config(config_name_or_path: str) -> Dict[str, Any]:
    path = Path(config_name_or_path)
    if not path.suffix:
        path = project_root / "configs" / f"rpt_{config_name_or_path}.json"
    elif not path.is_absolute():
        path = project_root / path
    with open(path, "r") as f:
        config = json.load(f)

    repeat_block = config.get("repeat_block")
    if repeat_block:
        start = int(repeat_block["start_step_index"])
        repeat_count = int(repeat_block["repeat_count"])
        block_length = int(repeat_block["block_length"])
        template_steps = list(config["steps"])
        block = template_steps[start:start + block_length]
        config["steps"] = template_steps[:start] + block * repeat_count

        extractors = dict(config.get("extractors", {}))
        if not extractors.get("pulse_pairs"):
            pul_labels = ["1.1C", "0.9C", "1.25C", "0.75C", "1.5C", "0.5C"]
            pulse_pairs = []
            for pul_idx in range(repeat_count):
                base = start + pul_idx * block_length
                for pulse_idx, label in enumerate(pul_labels):
                    baseline_step_index = base + pulse_idx * 2
                    pulse_pairs.append({
                        "label": f"pul{pul_idx + 1:02d}_{label}",
                        "baseline_step_index": baseline_step_index,
                        "pulse_step_index": baseline_step_index + 1,
                    })
            extractors["pulse_pairs"] = pulse_pairs
            config["extractors"] = extractors

    return config


DATASET_OCP_MAPPING: Dict[str, str] = {
    "Oxford_Kokam": "Marquis2019",
    "LG_M50T": "Chen2020",
    "XJTU": "Mohtat2020",
    "CALCE": "Mohtat2020",
    "LFP_Severson": "Prada2013",
    "A123": "Prada2013",
}


def resolve_ocp_parameter_set(dataset_name: str | None = None, explicit_ocp: str | None = None) -> str | None:
    """Resolve the appropriate PyBaMM OCP parameter set based on dataset name and explicit override."""
    if explicit_ocp:
        return explicit_ocp
    if dataset_name:
        clean = dataset_name.strip()
        for key, ocp in DATASET_OCP_MAPPING.items():
            if key.lower() in clean.lower():
                return ocp
    return None


def load_custom_ocp_from_file(path: str | Path) -> Callable[[Any], Any]:
    """Load empirical OCP tabular data (CSV or NumPy) and return a PyBaMM Interpolant callable."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Custom OCP file not found: {p}")
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        cols = list(df.columns)
        x_data = df[cols[0]].to_numpy(dtype=float)
        y_data = df[cols[1]].to_numpy(dtype=float)
    elif p.suffix.lower() in {".npz", ".npy"}:
        arr = np.load(p)
        if isinstance(arr, np.lib.npyio.NpzFile):
            x_data = arr["stoichiometry"] if "stoichiometry" in arr else arr[arr.files[0]]
            y_data = arr["ocp_v"] if "ocp_v" in arr else arr[arr.files[1]]
        else:
            x_data = arr[:, 0]
            y_data = arr[:, 1]
    else:
        raise ValueError(f"Unsupported custom OCP file extension: {p.suffix}")

    sort_idx = np.argsort(x_data)
    x_data = x_data[sort_idx]
    y_data = y_data[sort_idx]

    def _interp(stoich: Any) -> Any:
        return pybamm.Interpolant(x_data, y_data, stoich)

    return _interp


@dataclass
class DegradationModelConfig:
    parameter_set: str = "OKane2023"
    ocp_parameter_set: str | None = None
    dataset_name: str | None = None
    negative_ocp_path: str | None = None
    positive_ocp_path: str | None = None
    ambient_temperature_c: float = 25.0
    initial_soc: float | None = 0.0
    initial_stoichiometry_soc: float | None = None
    solver_preference: str = "idaklu"
    solver_rtol: float = 1e-6
    solver_atol: float = 1e-6
    solver_dt_max: float | None = None
    solver_max_step_decrease_count: int = 10
    return_solution_if_failed_early: bool = True
    early_stopping_soh_threshold: float = 90.0
    model_options: Dict[str, Any] = field(default_factory=_default_model_options)
    var_pts: Dict[str, int] = field(default_factory=_default_var_pts)
    parameter_updates: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ocp_parameter_set is None and self.dataset_name is not None:
            self.ocp_parameter_set = resolve_ocp_parameter_set(self.dataset_name, None)

    @classmethod
    def from_config_file(cls, config_path: Path | str) -> DegradationModelConfig:
        with open(config_path, "r") as f:
            data = json.load(f)
        temp_k = data.get("parameter_updates", {}).get("Ambient temperature [K]", 298.15)
        dataset = data.get("dataset") or data.get("dataset_name")
        ocp_param_set = resolve_ocp_parameter_set(dataset, data.get("ocp_parameter_set"))
        return cls(
            parameter_set=data.get("parameter_set", "OKane2023"),
            ocp_parameter_set=ocp_param_set,
            dataset_name=dataset,
            negative_ocp_path=data.get("negative_ocp_path"),
            positive_ocp_path=data.get("positive_ocp_path"),
            ambient_temperature_c=temp_k - 273.15,
            initial_soc=data.get("initial_soc", 0.0),
            initial_stoichiometry_soc=data.get("initial_stoichiometry_soc"),
            model_options=data.get("options", _default_model_options()),
            parameter_updates=data.get("parameter_updates", {}),
            solver_preference=data.get("solver_preference", "idaklu"),
            solver_rtol=data.get("solver_rtol", 1e-6),
            solver_atol=data.get("solver_atol", 1e-6),
            solver_dt_max=data.get("solver_dt_max", None),
            solver_max_step_decrease_count=data.get("solver_max_step_decrease_count", 10),
            return_solution_if_failed_early=data.get("return_solution_if_failed_early", True),
            early_stopping_soh_threshold=data.get("early_stopping_soh_threshold", 90.0),
            var_pts=data.get("var_pts", _default_var_pts()),
        )



@dataclass
class ProtocolConfig:
    period: str = "30 seconds"
    ageing_period: str = "30 seconds"
    rpt_period: str | None = None
    cycles_per_checkpoint: int = 10
    n_checkpoints: int = 5
    pre_ageing_steps: List[str] = field(default_factory=list)
    ageing_cycle_steps: List[str] | Dict[str, Any] = field(default_factory=_default_ageing_steps)
    checkpoint_throughput_targets_ah: Dict[int, float] = field(default_factory=dict)
    estimated_throughput_per_ageing_cycle_ah: float | None = None
    use_pul_rpt: bool = False
    rpt_config: str | None = None
    rpt_steps: List[str] = field(default_factory=list)
    rpt_extractors: Dict[str, Any] = field(default_factory=dict)
    include_bol_rpt: bool = False
    bol_steps: List[str] = field(default_factory=list)
    bol_repeats: int = 5
    bol_period: str | None = None
    bol_extractors: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.ageing_cycle_steps, dict):
            from degradation.protocol import parse_protocol
            self.ageing_cycle_steps = parse_protocol(self.ageing_cycle_steps)
        if self.rpt_config:
            rpt_config = _load_rpt_config(self.rpt_config)
            self.rpt_steps = list(rpt_config.get("steps", self.rpt_steps))
            self.rpt_extractors = dict(rpt_config.get("extractors", self.rpt_extractors))
            self.rpt_period = str(rpt_config.get("period", self.rpt_period or self.period))
        if self.use_pul_rpt and self.period == "30 seconds":
            self.period = "10 seconds"
        if self.rpt_period is None:
            self.rpt_period = self.period
        if not self.rpt_steps:
            self.rpt_steps = _pul_rpt_steps() if self.use_pul_rpt else _default_rpt_steps()
        if not self.rpt_extractors:
            self.rpt_extractors = _pul_extractors() if self.use_pul_rpt else _default_extractors()
        if not self.bol_steps:
            self.bol_steps = list(self.rpt_steps) if self.include_bol_rpt else _default_bol_steps()
        if not self.bol_extractors:
            self.bol_extractors = dict(self.rpt_extractors) if self.include_bol_rpt else _default_bol_extractors(self.bol_repeats)
        self.ageing_period = str(self.ageing_period or "30 seconds")
        self.rpt_period = str(self.rpt_period)
        self.bol_period = str(self.bol_period or self.rpt_period)


def cycles_for_checkpoint(protocol: ProtocolConfig, checkpoint: int, previous_checkpoint: int = 0) -> int:
    """Return aging cycles needed to align this checkpoint to throughput targets."""
    if not protocol.checkpoint_throughput_targets_ah:
        return protocol.cycles_per_checkpoint

    target = protocol.checkpoint_throughput_targets_ah.get(checkpoint)
    if target is None:
        return protocol.cycles_per_checkpoint

    previous_target = protocol.checkpoint_throughput_targets_ah.get(previous_checkpoint, 0.0)
    delta_throughput = max(float(target) - float(previous_target), 0.0)
    per_cycle = protocol.estimated_throughput_per_ageing_cycle_ah
    if per_cycle is None or per_cycle <= 0:
        return protocol.cycles_per_checkpoint
    return max(int(np.ceil(delta_throughput / per_cycle)), 0)


def select_solver(model_config: DegradationModelConfig) -> pybamm.BaseSolver:
    if model_config.solver_preference == "idaklu":
        return pybamm.IDAKLUSolver(
            rtol=model_config.solver_rtol,
            atol=model_config.solver_atol,
        )
    else:
        return pybamm.CasadiSolver(
            mode="safe",
            rtol=model_config.solver_rtol,
            atol=model_config.solver_atol,
            dt_max=model_config.solver_dt_max,
            max_step_decrease_count=model_config.solver_max_step_decrease_count,
            return_solution_if_failed_early=model_config.return_solution_if_failed_early,
            extra_options_setup={"max_num_steps": 100000},
        )


def safe_parameter_update(parameter_values: pybamm.ParameterValues, updates: Dict[str, Any]) -> None:
    keys = set(parameter_values.keys())
    filtered = {k: v for k, v in updates.items() if k in keys}
    if filtered:
        parameter_values.update(filtered, check_already_exists=False)


def get_cycle_tuple(protocol: ProtocolConfig, checkpoint: int | None = None) -> tuple[str, ...]:
    steps: List[str] = []
    if protocol.pre_ageing_steps:
        steps.extend(protocol.pre_ageing_steps)
    previous_checkpoint = max((checkpoint or 1) - 1, 0)
    n_cycles = (
        cycles_for_checkpoint(protocol, checkpoint, previous_checkpoint)
        if checkpoint is not None
        else protocol.cycles_per_checkpoint
    )
    for _ in range(n_cycles):
        steps.extend(protocol.ageing_cycle_steps)
    steps.extend(protocol.rpt_steps)
    return tuple(steps)


def get_experiment_cycle_steps(protocol: ProtocolConfig, checkpoint: int | None = None) -> tuple[Any, ...]:
    steps: List[Any] = []
    if protocol.pre_ageing_steps:
        steps.extend(pybamm.step.string(step, period=protocol.ageing_period) for step in protocol.pre_ageing_steps)
    previous_checkpoint = max((checkpoint or 1) - 1, 0)
    n_cycles = (
        cycles_for_checkpoint(protocol, checkpoint, previous_checkpoint)
        if checkpoint is not None
        else protocol.cycles_per_checkpoint
    )
    for _ in range(n_cycles):
        steps.extend(pybamm.step.string(step, period=protocol.ageing_period) for step in protocol.ageing_cycle_steps)
    steps.extend(pybamm.step.string(step, period=protocol.rpt_period) for step in protocol.rpt_steps)
    return tuple(steps)


def get_bol_experiment_steps(protocol: ProtocolConfig) -> tuple[Any, ...]:
    return tuple(pybamm.step.string(step, period=protocol.bol_period) for step in protocol.bol_steps)


def step_delta(step_solution: pybamm.Solution, variable_name: str) -> float:
    if isinstance(step_solution, pybamm.EmptySolution) or type(step_solution).__name__ == "EmptySolution":
        return 0.0
    values = step_solution[variable_name].entries
    return float(values[-1] - values[0])


def step_final(step_solution: pybamm.Solution, variable_name: str) -> float:
    if isinstance(step_solution, pybamm.EmptySolution) or type(step_solution).__name__ == "EmptySolution":
        return 0.0
    return float(step_solution[variable_name].entries[-1])


def step_min(step_solution: pybamm.Solution, variable_name: str) -> float:
    if isinstance(step_solution, pybamm.EmptySolution) or type(step_solution).__name__ == "EmptySolution":
        return 0.0
    return float(step_solution[variable_name].entries.min())


def step_max_abs_power(step_solution: pybamm.Solution) -> float:
    if isinstance(step_solution, pybamm.EmptySolution) or type(step_solution).__name__ == "EmptySolution":
        return 0.0
    current = step_solution["Current [A]"].entries
    voltage = step_solution["Terminal voltage [V]"].entries
    return float((abs(current) * voltage).max())


def compute_dcir_from_steps(rest_step: pybamm.Solution, pulse_step: pybamm.Solution) -> float:
    v_before = step_final(rest_step, "Terminal voltage [V]")
    v_after = step_min(pulse_step, "Terminal voltage [V]")
    i_before = step_final(rest_step, "Current [A]")
    i_after = step_final(pulse_step, "Current [A]")
    di = abs(i_before - i_after)
    return abs(v_before - v_after) / max(di, 1e-9)


def compute_two_rate_dcir_at_soc(
    reference_step: pybamm.Solution,
    measurement_step: pybamm.Solution,
    target_soc: float = 0.5,
    eps: float = 1e-9,
) -> float:
    """Estimate resistance from two discharge curves at the same state of charge."""

    def voltage_at_soc(step: pybamm.Solution, label: str) -> tuple[float, float]:
        if isinstance(step, pybamm.EmptySolution) or type(step).__name__ == "EmptySolution":
            raise RuntimeError(f"Two-rate DCIR {label} step is empty.")

        voltage = np.asarray(step["Terminal voltage [V]"].entries, dtype=float)
        current = np.asarray(step["Current [A]"].entries, dtype=float)
        discharge_capacity = np.asarray(step["Discharge capacity [A.h]"].entries, dtype=float)
        if voltage.size < 2 or current.size != voltage.size or discharge_capacity.size != voltage.size:
            raise RuntimeError(f"Two-rate DCIR {label} step has incompatible samples.")
        if not all(np.all(np.isfinite(values)) for values in (voltage, current, discharge_capacity)):
            raise RuntimeError(f"Two-rate DCIR {label} step contains non-finite samples.")

        delivered_capacity = discharge_capacity - discharge_capacity[0]
        total_capacity = float(delivered_capacity[-1])
        if total_capacity <= eps:
            raise RuntimeError(f"Two-rate DCIR {label} step has no delivered capacity.")

        soc = 1.0 - delivered_capacity / total_capacity
        order = np.argsort(soc)
        unique_soc, unique_indices = np.unique(soc[order], return_index=True)
        if unique_soc.size < 2 or target_soc < unique_soc[0] or target_soc > unique_soc[-1]:
            raise RuntimeError(f"Two-rate DCIR {label} step does not span target SOC {target_soc:.3f}.")

        return (
            float(np.interp(target_soc, unique_soc, voltage[order][unique_indices])),
            float(np.mean(current)),
        )

    reference_voltage, reference_current = voltage_at_soc(reference_step, "reference")
    measurement_voltage, measurement_current = voltage_at_soc(measurement_step, "measurement")
    current_difference = abs(measurement_current - reference_current)
    if current_difference <= eps:
        raise RuntimeError("Two-rate DCIR current difference is too small.")
    return abs(measurement_voltage - reference_voltage) / current_difference


def resolve_rpt_dcir_steps(
    steps: list,
    rpt_offset: int,
    extractors: Dict[str, Any],
) -> tuple[pybamm.Solution, pybamm.Solution]:
    """Resolve active two-rate steps without consulting retired pulse keys."""
    reference_index = extractors.get("dcir_reference_discharge_step_index")
    if reference_index is not None:
        return (
            steps[rpt_offset + int(reference_index)],
            steps[rpt_offset + int(extractors["dcir_measure_step_index"])],
        )
    return (
        steps[rpt_offset + int(extractors["dcir_rest_step_index"])],
        steps[rpt_offset + int(extractors["dcir_pulse_step_index"])],
    )


def compute_average_dcir_from_steps(
    baseline_step: pybamm.Solution,
    pulse_step: pybamm.Solution,
    label: str,
    eps: float = 1e-9,
) -> float:
    """Compute average PUL resistance from one baseline segment and one load pulse."""
    if isinstance(baseline_step, pybamm.EmptySolution) or type(baseline_step).__name__ == "EmptySolution":
        raise RuntimeError(f"PUL pulse {label} is invalid: baseline step is empty.")
    if isinstance(pulse_step, pybamm.EmptySolution) or type(pulse_step).__name__ == "EmptySolution":
        raise RuntimeError(f"PUL pulse {label} is invalid: pulse step is empty.")

    try:
        baseline_voltage = np.asarray(baseline_step["Terminal voltage [V]"].entries, dtype=float)
        pulse_voltage = np.asarray(pulse_step["Terminal voltage [V]"].entries, dtype=float)
        baseline_current = np.asarray(baseline_step["Current [A]"].entries, dtype=float)
        pulse_current = np.asarray(pulse_step["Current [A]"].entries, dtype=float)
    except Exception as exc:
        raise RuntimeError(f"PUL pulse {label} is invalid: failed to read voltage/current samples ({exc}).") from exc

    arrays = {
        "baseline voltage": baseline_voltage,
        "pulse voltage": pulse_voltage,
        "baseline current": baseline_current,
        "pulse current": pulse_current,
    }
    for name, values in arrays.items():
        if values.size == 0:
            raise RuntimeError(f"PUL pulse {label} is invalid: {name} has no samples.")
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"PUL pulse {label} is invalid: {name} contains non-finite samples.")

    voltage_delta = abs(float(np.mean(baseline_voltage)) - float(np.mean(pulse_voltage)))
    current_delta = abs(float(np.mean(baseline_current)) - float(np.mean(pulse_current)))
    if current_delta <= eps:
        raise RuntimeError(f"PUL pulse {label} is invalid: average current difference is too small.")
    return voltage_delta / current_delta


def compute_average_dcir_from_steps_or_none(
    baseline_step: pybamm.Solution,
    pulse_step: pybamm.Solution,
    label: str,
    eps: float = 1e-9,
) -> float | None:
    try:
        return compute_average_dcir_from_steps(
            baseline_step=baseline_step,
            pulse_step=pulse_step,
            label=label,
            eps=eps,
        )
    except RuntimeError as exc:
        if "step is empty" in str(exc):
            print(f"[Warning] Skipping PUL pulse {label}: {exc}", flush=True)
            return None
        raise


@dataclass
class PulDcirCollection:
    values: List[float]
    powers: List[float]
    row_updates: Dict[str, float]
    stopped_early: bool = False
    stop_label: str | None = None

    @property
    def last_valid(self) -> float | None:
        return self.values[-1] if self.values else None


def collect_pul_dcir_until_invalid(
    steps: list,
    rpt_offset: int,
    pulse_pairs: list[dict],
) -> PulDcirCollection:
    """Collect PUL DCIR values, stopping at the first empty/truncated PUL step."""
    values: List[float] = []
    powers: List[float] = []
    row_updates: Dict[str, float] = {}

    for pair in pulse_pairs:
        label = str(pair["label"])
        if "baseline_step_index" in pair and "pulse_step_index" in pair:
            baseline_step = steps[rpt_offset + int(pair["baseline_step_index"])]
            pulse_step = steps[rpt_offset + int(pair["pulse_step_index"])]
            dcir_value = compute_average_dcir_from_steps_or_none(baseline_step, pulse_step, label=label)
            if dcir_value is None:
                print(
                    f"[Warning] PUL extraction stopped at pulse {label}; "
                    "using the last valid pulse DCIR and skipping remaining PUL pulses.",
                    flush=True,
                )
                return PulDcirCollection(
                    values=values,
                    powers=powers,
                    row_updates=row_updates,
                    stopped_early=True,
                    stop_label=label,
                )
            pulse_power = step_max_abs_power(pulse_step)
            powers.append(pulse_power)
            values.append(dcir_value)
            row_updates[f"dcir_{label}_ohm"] = dcir_value
            row_updates[f"hppc_pulse_power_{label}_w"] = pulse_power
        else:
            rest_step = steps[rpt_offset + int(pair["rest_step_index"])]
            discharge_pulse_step = steps[rpt_offset + int(pair["discharge_pulse_step_index"])]
            charge_pulse_step = steps[rpt_offset + int(pair["charge_pulse_step_index"])]
            dcir_value = compute_dcir_from_steps(rest_step, discharge_pulse_step)
            discharge_power = step_max_abs_power(discharge_pulse_step)
            charge_power = step_max_abs_power(charge_pulse_step)
            powers.extend([discharge_power, charge_power])
            values.append(dcir_value)
            row_updates[f"dcir_{label}_ohm"] = dcir_value
            row_updates[f"hppc_discharge_power_{label}_w"] = discharge_power
            row_updates[f"hppc_charge_power_{label}_w"] = charge_power

    return PulDcirCollection(values=values, powers=powers, row_updates=row_updates)


def solution_trace_frame(step_solution: pybamm.Solution, checkpoint: int, trace_role: str, source: str) -> pd.DataFrame:
    if isinstance(step_solution, pybamm.EmptySolution) or type(step_solution).__name__ == "EmptySolution":
        return pd.DataFrame(
            {
                "checkpoint": checkpoint,
                "source": source,
                "trace_role": trace_role,
                "time_s": [],
                "current_a": [],
                "voltage_v": [],
                "capacity_ah": [],
            }
        )
    return pd.DataFrame(
        {
            "checkpoint": checkpoint,
            "source": source,
            "trace_role": trace_role,
            "time_s": step_solution["Time [s]"].entries,
            "current_a": step_solution["Current [A]"].entries,
            "voltage_v": step_solution["Terminal voltage [V]"].entries,
            "capacity_ah": np.abs(step_solution["Discharge capacity [A.h]"].entries - step_solution["Discharge capacity [A.h]"].entries[0]),
        }
    )


def diagnose_solver_failure(error: Exception) -> str:
    msg = str(error).lower()
    if "inconsistent initial conditions" in msg:
        return "Inconsistent initial conditions (typically caused by invalid parameter combination for electrode stoichiometry or state of charge)"
    if "ida_conv_fail" in msg or "ida solver" in msg:
        return "Sundials IDA solver convergence failure (stiff equations, too large solver step size or parameter values out of physical bounds)"
    if "step size" in msg or "too small" in msg:
        return "Step size became too small (solver stiffness, often alleviated by increasing spatial grid resolution var_pts)"
    if "singularity" in msg or "singular" in msg:
        return "Model singularity (divide-by-zero or undefined gradients in physical options/parameters)"
    return f"General Casadi/PyBaMM Solver Error: {type(error).__name__} ({str(error)})"


def build_pybamm_model(
    model_config: DegradationModelConfig | None = None,
) -> tuple[pybamm.BaseModel, pybamm.ParameterValues, pybamm.BaseSolver]:
    """Build PyBaMM DFN model, parameter values, and solver from DegradationModelConfig."""
    simulator = CoupledDegradationSimulator(model_config=model_config)
    params = simulator.build_parameter_values({})
    return simulator.model, params, simulator.solver


class CoupledDegradationSimulator:
    def __init__(self, model_config: DegradationModelConfig | None = None, protocol: ProtocolConfig | None = None):
        if model_config is None:
            config_path = project_root / "configs" / "degradation_config.json"
            if config_path.exists():
                try:
                    model_config = DegradationModelConfig.from_config_file(config_path)
                except Exception as e:
                    print(f"[Warning] Failed to load config from {config_path}: {e}")
                    model_config = DegradationModelConfig()
            else:
                model_config = DegradationModelConfig()
                
        self.model_config = model_config
        self.protocol = protocol or ProtocolConfig()
        self.base_parameter_values = load_parameter_values_helper(self.model_config.parameter_set)
        
        # Convert PyBaMM tuple-valued options loaded from JSON lists.
        options = dict(self.model_config.model_options)
        for option_name in ("particle mechanics", "particle phases"):
            if option_name in options and isinstance(options[option_name], list):
                options[option_name] = tuple(options[option_name])
            
        self.model = pybamm.lithium_ion.DFN(options)
        self.solver = select_solver(self.model_config)

    def build_parameter_values(self, parameter_overrides: Dict[str, Any]) -> pybamm.ParameterValues:
        parameter_values = self.base_parameter_values.copy()

        if self.model_config.ocp_parameter_set:
            ocp_values = load_parameter_values_helper(self.model_config.ocp_parameter_set)
            safe_parameter_update(
                parameter_values,
                {
                    key: ocp_values[key]
                    for key in [
                        "Negative electrode OCP [V]",
                        "Negative electrode OCP entropic change [V.K-1]",
                        "Positive electrode OCP [V]",
                        "Positive electrode OCP entropic change [V.K-1]",
                    ]
                    if key in ocp_values
                },
            )

        if self.model_config.negative_ocp_path:
            neg_ocp_fn = load_custom_ocp_from_file(self.model_config.negative_ocp_path)
            parameter_values.update({"Negative electrode OCP [V]": neg_ocp_fn}, check_already_exists=False)

        if self.model_config.positive_ocp_path:
            pos_ocp_fn = load_custom_ocp_from_file(self.model_config.positive_ocp_path)
            parameter_values.update({"Positive electrode OCP [V]": pos_ocp_fn}, check_already_exists=False)
        
        # Apply any default parameter updates from configuration file
        if self.model_config.parameter_updates:
            safe_parameter_update(parameter_values, self.model_config.parameter_updates)
            
        safe_parameter_update(
            parameter_values,
            {"Ambient temperature [K]": self.model_config.ambient_temperature_c + 273.15},
        )
        safe_parameter_update(parameter_values, parameter_overrides)
        if self.model_config.initial_stoichiometry_soc is not None:
            parameter_values.set_initial_state(
                float(self.model_config.initial_stoichiometry_soc),
                options=self.model.options,
            )
        return parameter_values

    def run(
        self,
        parameter_overrides: Dict[str, Any] | None = None,
        output_csv: Path | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        parameter_overrides = parameter_overrides or {}
        rows: List[Dict[str, float]] = []
        trace_frames: List[pd.DataFrame] = []
        feature_frames: List[pd.DataFrame] = []
        starting_solution = None

        if self.protocol.include_bol_rpt:
            try:
                cycle_definition = get_bol_experiment_steps(self.protocol)
                experiment = pybamm.Experiment([cycle_definition])
                parameter_values = self.build_parameter_values(parameter_overrides=parameter_overrides)
                simulation = pybamm.Simulation(
                    self.model,
                    parameter_values=parameter_values,
                    experiment=experiment,
                    solver=self.solver,
                    var_pts=self.model_config.var_pts,
                )
                solve_kwargs: Dict[str, Any] = {"calc_esoh": False}
                if self.model_config.initial_soc is not None:
                    solve_kwargs["initial_soc"] = self.model_config.initial_soc
                solution = simulation.solve(**solve_kwargs)
                cycle_solution = solution.cycles[-1]
                if len(cycle_solution.steps) < len(cycle_definition):
                    raise RuntimeError(
                        f"BOL/CP0 simulation terminated early "
                        f"(completed {len(cycle_solution.steps)}/{len(cycle_definition)} steps)."
                    )
                summary_row, trace_df, feature_df = self.extract_cycle_artifacts(
                    cycle_solution=cycle_solution,
                    checkpoint=0,
                    extractors=self.protocol.bol_extractors,
                    sequence_len=len(self.protocol.bol_steps),
                )
                rows.append(summary_row)
                trace_frames.append(trace_df)
                feature_frames.append(feature_df)
                starting_solution = solution
            except Exception as e:
                diagnosis = diagnose_solver_failure(e)
                print(
                    f"[Simulator Failure] Solver non-convergence during BOL/CP0 simulation!\n"
                    f"Parameters Overrides: {parameter_overrides}\n"
                    f"Diagnosis: {diagnosis}\n"
                    f"Original Error: {e}",
                    flush=True,
                )
                raise e

        for checkpoint in range(1, self.protocol.n_checkpoints + 1):
            try:
                cycle_definition = get_experiment_cycle_steps(self.protocol, checkpoint=checkpoint)
                experiment = pybamm.Experiment([cycle_definition])
                parameter_values = self.build_parameter_values(parameter_overrides=parameter_overrides)
                
                simulation = pybamm.Simulation(
                    self.model,
                    parameter_values=parameter_values,
                    experiment=experiment,
                    solver=self.solver,
                    var_pts=self.model_config.var_pts,
                )
                solve_kwargs: Dict[str, Any] = {"starting_solution": starting_solution}
                if starting_solution is None and self.model_config.initial_soc is not None:
                    solve_kwargs["initial_soc"] = self.model_config.initial_soc
                solve_kwargs["calc_esoh"] = False
                
                solution = simulation.solve(**solve_kwargs)
                cycle_solution = solution.cycles[-1]
                
                # Check if the checkpoint completed all expected steps (RPT reached)
                expected_steps = len(cycle_definition)
                if len(cycle_solution.steps) < expected_steps:
                    print(
                        f"[Early Stopping] Simulation terminated early during checkpoint {checkpoint} "
                        f"(completed {len(cycle_solution.steps)}/{expected_steps} steps). RPT not reached. Stopping simulation.",
                        flush=True
                    )
                    break
                
                summary_row, trace_df, feature_df = self.extract_cycle_artifacts(
                    cycle_solution=cycle_solution,
                    checkpoint=checkpoint,
                )
                rows.append(summary_row)
                trace_frames.append(trace_df)
                feature_frames.append(feature_df)
                starting_solution = solution
                
                # Check stopping criterion: SOH (discharge capacity) drops below threshold of the first RPT capacity
                base_cap = rows[0]["capacity_01c_ah"]
                soh = 100.0 * summary_row["capacity_01c_ah"] / max(base_cap, 1e-9)
                if soh < self.model_config.early_stopping_soh_threshold:
                    print(
                        f"[Early Stopping] SOH dropped to {soh:.2f}% (< {self.model_config.early_stopping_soh_threshold:.1f}%) at checkpoint {checkpoint}. Stopping simulation.",
                        flush=True
                    )
                    break
            except Exception as e:
                diagnosis = diagnose_solver_failure(e)
                print(
                    f"[Simulator Failure] Solver non-convergence at checkpoint {checkpoint}!\n"
                    f"Parameters Overrides: {parameter_overrides}\n"
                    f"Diagnosis: {diagnosis}\n"
                    f"Original Error: {e}",
                    flush=True
                )
                raise e

        if not rows:
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            
        summary = compute_soh_pct(pd.DataFrame(rows))
        traces = pd.concat(trace_frames, ignore_index=True) if trace_frames else pd.DataFrame()
        features = pd.concat(feature_frames, ignore_index=True) if feature_frames else pd.DataFrame()
        
        if output_csv is not None:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            summary.to_csv(output_csv, index=False)
            
        return summary, traces, features

    def extract_cycle_artifacts(
        self,
        cycle_solution: pybamm.Solution,
        checkpoint: int,
        extractors: Dict[str, Any] | None = None,
        sequence_len: int | None = None,
    ) -> tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
        steps = cycle_solution.steps
        sequence_len = sequence_len or len(self.protocol.rpt_steps)
        if len(steps) < sequence_len:
            raise RuntimeError(
                f"Checkpoint {checkpoint} failed before completing the full diagnostic sequence. "
                f"Expected at least {sequence_len} steps, got {len(steps)}."
            )
        rpt_offset = len(steps) - sequence_len
        extractors = extractors or self.protocol.rpt_extractors
        target_throughput_ah = self.protocol.checkpoint_throughput_targets_ah.get(checkpoint)

        capacity_step = steps[rpt_offset + int(extractors["capacity_step_index"])]
        low_rate_discharge_step = steps[rpt_offset + int(extractors["low_rate_discharge_step_index"])]
        low_rate_charge_step = steps[rpt_offset + int(extractors["low_rate_charge_step_index"])]
        include_resistance = bool(extractors.get("include_resistance", True))
        r50_ohm = None
        hppc_power_w = None
        if include_resistance:
            dcir_measure_step_index = extractors.get("dcir_measure_step_index", extractors.get("dcir_pulse_step_index"))
            power_step_index = extractors.get("power_step_index", extractors.get("hppc_pulse_step_index"))
            if dcir_measure_step_index is None or power_step_index is None:
                raise KeyError(
                    "RPT extractors require dcir_measure_step_index/power_step_index "
                    "or legacy dcir_pulse_step_index/hppc_pulse_step_index."
                )
            power_step = steps[rpt_offset + int(power_step_index)]
            fixed_r50 = extractors.get("fixed_r50_ohm")
            dcir_reference_step_index = extractors.get("dcir_reference_discharge_step_index")
            if fixed_r50 is not None:
                r50_ohm = float(fixed_r50)
            else:
                dcir_reference_step, dcir_measure_step = resolve_rpt_dcir_steps(steps, rpt_offset, extractors)
            if fixed_r50 is None and dcir_reference_step_index is None:
                r50_ohm = compute_dcir_from_steps(dcir_reference_step, dcir_measure_step)
            elif fixed_r50 is None:
                r50_ohm = compute_two_rate_dcir_at_soc(dcir_reference_step, dcir_measure_step)
            hppc_power_w = step_max_abs_power(power_step)

        row = {
            "checkpoint": checkpoint,
            "cycle": sum(
                cycles_for_checkpoint(self.protocol, cp, max(cp - 1, 0))
                for cp in range(1, checkpoint + 1)
            ),
            "capacity_01c_ah": step_delta(capacity_step, "Discharge capacity [A.h]"),
            "throughput_ah": step_final(cycle_solution, "Throughput capacity [A.h]"),
            "target_throughput_ah": target_throughput_ah if target_throughput_ah is not None else np.nan,
            "lli_pct": step_final(cycle_solution, "Loss of lithium inventory [%]"),
            "lam_ne_pct": step_final(cycle_solution, "Loss of active material in negative electrode [%]"),
            "lam_pe_pct": step_final(cycle_solution, "Loss of active material in positive electrode [%]"),
            "neg_porosity": step_final(cycle_solution, "X-averaged negative electrode porosity"),
            "voltage_v": step_final(cycle_solution, "Terminal voltage [V]"),
        }
        if include_resistance:
            row["r50_ohm"] = float(r50_ohm)
            row["hppc_power_w"] = float(hppc_power_w)
        for variable in [
            "Loss of capacity to negative SEI [A.h]",
            "Loss of capacity to negative SEI on cracks [A.h]",
            "Loss of capacity to negative lithium plating [A.h]",
        ]:
            try:
                key = variable.lower().replace(" ", "_").replace("[a.h]", "ah").replace("%", "pct")
                row[key] = step_final(cycle_solution, variable)
            except KeyError:
                continue

        pulse_pairs = extractors.get("pulse_pairs", [])
        if include_resistance and pulse_pairs:
            pulse_powers: List[float] = [row["hppc_power_w"]]
            pulse_collection = collect_pul_dcir_until_invalid(steps, rpt_offset, pulse_pairs)
            pulse_powers.extend(pulse_collection.powers)
            pulse_dcir_values = pulse_collection.values
            row.update(pulse_collection.row_updates)
            if not pulse_dcir_values:
                print(
                    "[Warning] PUL extraction skipped all pulse pairs; keeping primary DCIR value.",
                    flush=True,
                )
                row["dcir_mean_ohm"] = np.nan
                row["hppc_power_w"] = max(pulse_powers)
            elif pulse_collection.stopped_early:
                row["r50_ohm"] = float(pulse_dcir_values[-1])
                row["dcir_mean_ohm"] = float(np.mean(pulse_dcir_values))
                row["hppc_power_w"] = max(pulse_powers)
                row["pul_dcir_status"] = f"stopped_at_{pulse_collection.stop_label}"
            else:
                middle_idx = int(extractors.get("dcir_pulse_pair_index", len(pulse_dcir_values) // 2))
                if middle_idx < 0 or middle_idx >= len(pulse_dcir_values):
                    print(
                        f"[Warning] Pulse DCIR index {middle_idx} is outside "
                        f"{len(pulse_dcir_values)} valid pulse pairs; using the middle valid pulse.",
                        flush=True,
                    )
                    middle_idx = len(pulse_dcir_values) // 2
                row["r50_ohm"] = float(pulse_dcir_values[middle_idx])
                row["dcir_mean_ohm"] = float(np.mean(pulse_dcir_values))
                row["hppc_power_w"] = max(pulse_powers)

        discharge_trace = solution_trace_frame(
            low_rate_discharge_step, checkpoint=checkpoint, trace_role="low_rate_discharge", source="sim"
        )
        charge_trace = solution_trace_frame(
            low_rate_charge_step, checkpoint=checkpoint, trace_role="low_rate_charge", source="sim"
        )
        trace_df = pd.concat([discharge_trace, charge_trace], ignore_index=True)

        try:
            discharge_features = compute_dqdv_curve(discharge_trace)
        except Exception:
            discharge_features = CurveFeatures(
                voltage_grid_v=np.linspace(2.5, 4.2, 256),
                dq_dv=np.zeros(256),
                ica=np.zeros(256),
                peak_voltage_v=2.5,
                peak_height=0.0,
                area_abs=0.0
            )

        try:
            charge_features = compute_dqdv_curve(charge_trace)
        except Exception:
            charge_features = CurveFeatures(
                voltage_grid_v=np.linspace(2.5, 4.2, 256),
                dq_dv=np.zeros(256),
                ica=np.zeros(256),
                peak_voltage_v=2.5,
                peak_height=0.0,
                area_abs=0.0
            )

        row.update(
            {
                "dqdv_peak_v_discharge": discharge_features.peak_voltage_v,
                "dqdv_peak_h_discharge": discharge_features.peak_height,
                "ica_area_discharge": discharge_features.area_abs,
                "dqdv_peak_v_charge": charge_features.peak_voltage_v,
                "dqdv_peak_h_charge": charge_features.peak_height,
                "ica_area_charge": charge_features.area_abs,
            }
        )
        feature_df = pd.concat(
            [
                features_to_frame(
                    checkpoint=checkpoint, source="sim", trace_role="low_rate_discharge", features=discharge_features
                ),
                features_to_frame(
                    checkpoint=checkpoint, source="sim", trace_role="low_rate_charge", features=charge_features
                ),
            ],
            ignore_index=True,
        )
        return row, trace_df, feature_df
