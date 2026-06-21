# Double Low-Rate RPT Design

## Objective

Use two consecutive low-rate full charge/discharge cycles for every diagnostic RPT,
including CP0/BOL and each ageing checkpoint. This gives every reported checkpoint
the same diagnostic Throughput capacity definition.

## Protocol

The active no-PUL RPT contains two identical five-step cycles:

1. Rest for 30 minutes.
2. Charge at 0.1C until 4.2 V.
3. Hold at 4.2 V until C/100.
4. Rest for 30 minutes.
5. Discharge at 0.1C until 2.5 V.

The second cycle repeats steps 1 through 5 immediately. `rpt_short.json`,
`rpt_long.json`, and the simulator default must contain the same ten steps.

## Feature Extraction

Calibration artifacts are extracted from the second cycle, which represents the
repeatable post-conditioning diagnostic state:

- capacity, DCIR measurement, power, and low-rate discharge use step index 9;
- low-rate charge uses step index 6;
- DCIR rest uses step index 8.

`throughput_ah` remains the final PyBaMM Throughput capacity value at the end of
the full ten-step RPT. The same RPT and extractors are copied to BOL when
`include_bol_rpt=True`.

## Compatibility

The active no-PUL extractor names remain `dcir_measure_step_index` and
`power_step_index`. Legacy PUL extractor aliases remain supported only for
explicit legacy PUL protocols; they are not present in active calibration
configuration.

## Validation

Tests must prove that default and JSON RPT protocols have ten steps, that all
active extraction indices select the second cycle, and that BOL uses the same
steps and extractors. Existing loss and no-PUL assertions remain unchanged.
