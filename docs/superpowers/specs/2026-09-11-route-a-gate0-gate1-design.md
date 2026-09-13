# Route A Gate 0–1 Design: Physics Contract and P2D Pilot

## Decision

Route A is approved for the first implementation slice. Gate 0 unifies the
four-stage MSCC contract and runtime configuration. Gate 1 makes the P2D pilot
fail closed when required physical channels are missing and audits the pilot
dataset before any surrogate or RL training consumes it.

The selected protocol semantics are:

- The action is exactly `[C1, C2, C3, C4]`.
- The first three stages cover 0–20%, 20–40%, and 40–60% SOC.
- The fourth CC stage starts at 60% SOC and continues at `C4` until the
  terminal voltage reaches 4.2 V; it is therefore not described as a strict
  60–80% interval in executable protocol metadata.
- CV then holds at 4.2 V until the fixed 0.15 A cutoff. `I_cut` is not an
  action component.

## Gate 0 contract

`LifecycleAction`, `state_schema.json`, RL configuration, replay buffers,
Actor/Critic defaults, RUL feature dimensions, and P2D dataset metadata all
use four action channels. Legacy three-channel conversion is rejected rather
than silently padded. The loaded ensemble preserves runtime physical options
such as `i_cut_fixed_a` and `soc_intervals`.

The canonical schema records units, channel ordering, and protocol version.
Dataset generation bounds are identical to SafetyShield bounds:
`[0.5,0.5,0.5,0.4] <= action <= [3.0,2.5,2.0,1.5]`.

## Gate 1 physical-label contract

The P2D extractor queries the solved solution by explicit variable names,
including `Negative electrode lithium plating reaction overpotential [V]`.
Missing required variables raise a descriptive error. A constant `+0.05 V`
fallback is forbidden. A pilot audit checks sample count, finite values,
action bounds, diagnostic units, and whether safety channels contain variation
before allowing downstream training.

This slice does not claim that the existing lifetime proxy is already a
validated physical RUL model. It only makes the P2D transition labels
traceable and blocks invalid data from entering Stage C/D.

## Verification gates

1. Contract tests pass with no three-dimensional action assumptions.
2. Protocol tests assert four CC/CV semantics and the fixed 0.15 A cutoff.
3. Extractor tests prove the exact plating variable is read and missing
   variables fail closed.
4. A small real PyBaMM pilot is generated and audited; its manifest records
   seed, action bounds, cutoff, solver, and output path.
5. No surrogate or RL job is submitted until the pilot audit passes.
