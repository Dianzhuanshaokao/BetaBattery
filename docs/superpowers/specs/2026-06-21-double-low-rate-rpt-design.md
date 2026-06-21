# Double Low-Rate RPT Design

## Objective

Use two consecutive low-rate full charge/discharge cycles for every diagnostic RPT,
including CP0/BOL and each ageing checkpoint. The cycles give every reported
checkpoint the same diagnostic Throughput capacity definition and provide a
same-SOC, two-rate resistance measurement.

## Protocol

The active no-PUL RPT contains two consecutive five-step cycles:

1. First cycle: rest for 30 minutes, charge at 0.1C until 4.2 V, hold at 4.2 V
   until C/100, rest for 30 minutes, then discharge at 0.1C until 2.5 V.
2. Second cycle: rest for 30 minutes, charge at 0.3C until 4.2 V, hold at 4.2 V
   until C/100, rest for 30 minutes, then discharge at 0.3C until 2.5 V.

`rpt_short.json`, `rpt_long.json`, and the simulator default must contain the
same ten steps.

## Feature Extraction

Capacity and dQ/dV artifacts are extracted from the first, 0.1C cycle:

- capacity and low-rate discharge use step index 4;
- low-rate charge uses step index 1.

DCIR is the 50% SOC resistance between the two discharge curves:

`R_50 = abs(V_0.1C(50% SOC) - V_0.3C(50% SOC)) / abs(I_0.3C - I_0.1C)`.

SOC is derived independently for each step as
`1 - discharge_capacity / final_discharge_capacity`, then the terminal voltage
is linearly interpolated at 50% SOC. The current values are the mean finite
currents from the corresponding discharge steps. The active extractor records
`dcir_reference_discharge_step_index=4` for 0.1C and
`dcir_measure_step_index=9` for 0.3C; `power_step_index=9` reports the 0.3C
diagnostic power. A missing 50% SOC crossing, non-finite trace, or near-zero
current difference raises a clear extraction error rather than writing an
invalid DCIR.

`throughput_ah` remains the final PyBaMM Throughput capacity value at the end of
the full ten-step RPT. The same RPT and extractors are copied to BOL when
`include_bol_rpt=True`.

## Compatibility

The active no-PUL extractor names are
`dcir_reference_discharge_step_index`, `dcir_measure_step_index`, and
`power_step_index`. Legacy PUL extractor aliases remain supported only for
explicit legacy PUL protocols; they are not present in active calibration
configuration.

## Validation

Tests must prove that default and JSON RPT protocols have ten steps with 0.1C
then 0.3C cycles, that capacity/dQdV use the first cycle, that the R_50 formula
uses interpolated 50% SOC voltage and the actual current difference, and that
BOL uses the same steps and extractors. Existing loss and no-PUL assertions
remain unchanged.
