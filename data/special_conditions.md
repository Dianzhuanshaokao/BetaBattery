# Battery Special Operating Conditions Log

This document defines the abbreviations and protocols for special operating conditions used in naming the folders inside the `data/` directory.

Folder naming convention:
- **Standard Aging**: `{Temperature}T_{DischargeRate}C` (e.g., `25T_1C`, `45T_2C`)
- **Special Conditions**: `{Temperature}T_{SpecialConditionAbbreviation}` (e.g., `25T_DST`, `45T_FC`)

---

## Special Operating Conditions Catalog

### 1. DST (Dynamic Stress Test)
* **Description**: A highly dynamic, representative electric vehicle driving cycle profile based on the US Federal Urban Driving Schedule. It consists of multiple charge and discharge pulses of varying power levels.
* **Purpose**: Evaluates mechanical degradation (cracking) and thermal effects under dynamic, real-world current profiles.
* **Example Folder**: `25T_DST` (DST cycling at 25°C ambient temperature).

### 2. FC (Fast Charging)
* **Description**: High-rate charging protocols (e.g., 3C or step-charging profiles like 4C -> 3C -> 1C) combined with low-rate discharging (e.g., 0.5C).
* **Purpose**: Specifically designed to trigger and accelerate **lithium plating** at the negative electrode, allowing calibration of `plating_rate_constant`.
* **Example Folder**: `45T_FC` (Fast charging cycling at 45°C ambient temperature).

### 3. HPPC (Hybrid Pulse Power Characterization)
* **Description**: A test profile consisting of a series of single charge and discharge current pulses at different State of Charge (SOC) levels.
* **Purpose**: Used to extract open-circuit voltage (OCV), ohmic resistance, and charge transfer kinetics across different SOCs.
* **Example Folder**: `15T_HPPC` (HPPC pulse test conducted at 15°C).

---

## Dataset Structures and Origins

### 1. CALCE (data/CALCE/)
* **Origin**: CALCE Battery Research Group, University of Maryland. Collected on Samsung INR18650-20R cells (2.0 Ah nominal capacity).
* **Description**: Contains clean discharge voltage curves and degradation test data.
* **Key Files**:
  - `SP1_25C_LC_OCV_11_5_2015.csv`: Low-rate OCV discharge curve at 25°C.
  - `SP2_25C_DST.csv`: Dynamic Stress Test (DST) cycling data at 25°C.
  - `SP2_25C_FUDS.csv`: Federal Urban Driving Schedule (FUDS) cycling data at 25°C.
  - `SP2_25C_US06.csv`: US06 high-acceleration driving schedule cycling data at 25°C.

### 2. LG M50T (data/LG_M50T/)
* **Origin**: Zenodo public dataset (https://zenodo.org/records/10637534). Collected on LG M50T cylindrical cells (5.0 Ah nominal capacity, Graphite-Silicon composite negative electrode and NCM811 positive electrode).
* **Description**: Comprehensive long-term degradation tests across multiple temperatures, protocols, and cathode configurations.
* **Experiment Types (from `experiment_metadata.xlsx`)**:
  - `Expt1_Si/` (Expt 1 - Si-based Degradation): `0-30% SoC` cycling. Designed to emphasize degradation driven by the silicon-containing negative electrode.
  - `Expt2_C/` (Expt 2,2 - C-based Degradation 2): `70-85% SoC` cycling. A graphite/carbon-focused reference ageing regime with reduced silicon contribution.
  - `Expt3_Cathode_Plating/` (Expt 3 - Cathode Degradation and Li-Plating): `85-100% SoC` cycling. Targets high-SOC cathode degradation and low-temperature lithium-plating behaviour.
  - `Expt4_DriveCycle/` (Expt 4 - Drive Cycle Aging (Control)): `drivecycle` ageing. Uses dynamic EV-style drive-cycle current profiles rather than a fixed SoC-window constant-current protocol.
  - `Expt5_StandardCycle/` (Expt 5 - Standard Cycle Aging (Control)): `0-100% SoC` full-range standard cycle ageing used as a control condition.
* **Experiment-to-Parameter Sensitivity Mapping**:
  - `Expt1_Si/`:
    - **Most suitable current calibration targets**: `negative_lam_rate`, `negative_critical_stress`, and secondarily `sei_lithium_diffusivity`. The low-SoC `0-30%` window is the most directly aligned with silicon/negative-electrode mechanical degradation, so this experiment is the strongest fit for stress-driven negative-electrode LAM parameters.
    - **Also sensitive, but not explicitly calibrated today**: silicon-specific LAM partitioning (`LAM NE_Si` vs `LAM NE_Gr`), crack-surface growth, SEI growth on freshly cracked surfaces, electrode expansion/hysteresis, and low-SOC impedance evolution.
  - `Expt2_C/`:
    - **Most suitable current calibration targets**: `negative_lam_rate` and `sei_lithium_diffusivity`, with weaker sensitivity to `negative_critical_stress`. The `70-85% SoC` window is a better reference regime for graphite/carbon ageing than for silicon-dominated swelling, so it is useful for separating generic anode ageing from the stronger silicon signature in Expt 1.
    - **Also sensitive, but not explicitly calibrated today**: graphite-specific active-material loss, anode stoichiometry-window effects, SEI thickening under moderate-high SoC storage/cycling, electrolyte depletion, and resistance growth mechanisms separated from capacity-fade mechanisms.
  - `Expt3_Cathode_Plating/`:
    - **Most suitable current calibration targets**: `plating_rate_constant`, `positive_lam_rate`, and secondarily `sei_lithium_diffusivity`. The `85-100% SoC` window and experiment purpose make this the clearest fit for lithium plating and cathode-side ageing within the current 5-parameter set.
    - **Also sensitive, but not explicitly calibrated today**: reversible vs irreversible plating split, dead-lithium accumulation, cathode impedance rise, cathode surface reconstruction, transition-metal dissolution, electrolyte oxidation at high SoC, and temperature-dependent plating onset.
  - `Expt4_DriveCycle/`:
    - **Most suitable current calibration targets**: no single parameter dominates; this experiment is best used as a joint validation or multi-objective calibration regime for `negative_lam_rate`, `positive_lam_rate`, `sei_lithium_diffusivity`, and in some cases `plating_rate_constant`. Dynamic drive-cycle loading excites mixed mechanisms rather than isolating one clean degradation source.
    - **Also sensitive, but not explicitly calibrated today**: thermal transients, rate-dependent overpotential effects, path-dependent cracking, pulse-induced resistance growth, dynamic lithium inventory imbalance, and protocol-specific recovery/relaxation behaviour.
  - `Expt5_StandardCycle/`:
    - **Most suitable current calibration targets**: `sei_lithium_diffusivity`, `negative_lam_rate`, and `positive_lam_rate`. As a `0-100% SoC` control ageing dataset, this is the best baseline for whole-cell aggregate fade and for checking whether calibrated parameters remain plausible under a conventional full-window cycle protocol.
    - **Also sensitive, but not explicitly calibrated today**: full-window cathode/anode stoichiometric drift, cumulative electrolyte loss, resistance-rise decomposition, reversible capacity slippage, calendar-plus-cycling interaction, and protocol-averaged degradation modes that are not cleanly attributable to one electrode.
* **Interpretation Notes**:
  - The “most suitable current calibration targets” above refer only to the 5 parameters currently listed in `configs/calibration_spec.json`: `sei_lithium_diffusivity`, `plating_rate_constant`, `negative_lam_rate`, `negative_critical_stress`, and `positive_lam_rate`.
  - “Also sensitive” means the experiment likely contains information about those mechanisms, but the current BetaBattery calibration pipeline does **not** isolate or explicitly identify them as separate fitted parameters.
* **Recommended Role in the BetaBattery Workflow**:
  - `Expt1_Si/`: **Priority role = sequential calibration**. The repeated low-SoC ageing progression is the clearest place to track drift in negative-electrode mechanical degradation parameters over checkpoints. It is also useful for static calibration when the goal is to anchor silicon-dominated anode ageing.
  - `Expt2_C/`: **Priority role = static calibration**. This is the cleanest reference experiment for fitting a baseline anode-ageing parameter set with less silicon-dominated behaviour than Expt 1. It can also serve as a secondary validation set against other anode-focused conditions.
  - `Expt3_Cathode_Plating/`: **Priority role = static calibration**. This is the strongest targeted dataset for fitting `plating_rate_constant` and checking sensitivity of `positive_lam_rate` under high-SoC stress. After static fitting, it should also be reused as a stress-test validation set for plating behaviour.
  - `Expt4_DriveCycle/`: **Priority role = validation set**. Because it mixes mechanisms under dynamic loading, it is better suited to checking whether parameters calibrated on cleaner experiments generalize to realistic duty cycles than to serving as the first identification dataset.
  - `Expt5_StandardCycle/`: **Priority role = validation set** with **secondary use for sequential calibration**. Its full-window control cycling is the best general-purpose sanity check for whole-cell degradation realism. It becomes useful for sequential calibration only after the targeted Expt 1 and Expt 3 parameter anchors are already stable.
  - **Practical recommendation**:
    - Start static calibration from `Expt2_C/` and `Expt3_Cathode_Plating/`.
    - Use `Expt1_Si/` first for sequential checkpoint-by-checkpoint parameter drift analysis.
    - Hold out `Expt4_DriveCycle/` and `Expt5_StandardCycle/` primarily for out-of-regime validation.
* **Key Subfolders and Files**:
  - `Expt1_Si/` (Renamed from *Expt 1 - Si-based Degradation*): Focuses on the degradation behavior driven by Silicon volume changes in the negative electrode.
  - `Expt2_C/` (Renamed from *Expt 2,2 - C-based Degradation 2*): Reference graphite-based (carbon) degradation behavior.
  - `Expt3_Cathode_Plating/` (Renamed from *Expt 3 - Cathode Degradation and Li-Plating*): Specifically examines cathode active material loss and low-temperature lithium plating.
  - `Expt4_DriveCycle/` (Renamed from *Expt 4 - Drive Cycle Aging (Control)*): Battery degradation under standard electric vehicle drive-cycle profiles.
  - `Expt5_StandardCycle/` (Renamed from *Expt 5 - Standard Cycle Aging (Control)*): Regular constant-current charging/discharging aging tests.
  - `cleaned/`: Standardized output directory generated by the preprocessing script `process_lg_m50.py`. It holds resampled, cycle-aligned cells (e.g. `10T_1C_Expt1_Si_cell_A/`), each containing:
    - `summary.csv`: Cycle-by-cycle capacity (`soh_pct`), checkpoint numbers, and `dcir_ohm` measurements.
    - `traces.csv`: Standardized discharge trace time-series curves for state estimation.
  - `experiment_metadata.xlsx`: The master test log cataloguing all cell experiments, channels, temperatures, and aging protocols.
  - `Battery_Degradation_Data_example_notebook.ipynb`: Example notebook provided by the authors for data inspection.
