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
