# Five-Feature R50 SBI Design

## Objective

Replace the active SBI feature contract with five per-checkpoint summary features:

1. SOH
2. R_50, the two-rate 50% SOC differential resistance
3. LLI
4. LAM_NE
5. LAM_PE

The new experimental and simulation configuration directly replaces the prior
active contract. dQ/dV peak voltage, peak height, and area are not retained in
the SBI vector, training data, or loss.

## RPT and CP0 Extraction

The active RPT remains the paired 0.1C and 0.3C full charge/discharge protocol.
Its extractors use only the active two-rate fields: 0.1C reference-discharge
step, 0.3C measurement-discharge step, capacity step, low-rate trace steps,
and power step. Active CP0/BOL extraction uses the same fields and never reads
the retired `dcir_pulse_step_index` or `hppc_pulse_step_index` names.

`R_50` is calculated from the terminal-voltage difference at 50% SOC divided by
the difference of mean discharge currents. Invalid curves or a near-zero current
difference fail the simulation rather than producing a fabricated feature.

## SBI Feature and Loss Contract

For each checkpoint, simulation and experimental feature extraction emit:

`[soh_pct, r50_ohm, lli_pct, lam_ne_pct, lam_pe_pct]`.

Clipping and missing-checkpoint penalties use exactly these five positions.
The weighted MPE loss skips CP0 and is:

`1/2 MPE_SOH + 1/8 MPE_R50 + 1/8 MPE_LLI + 1/8 MPE_LAM_NE + 1/8 MPE_LAM_PE`.

## Data Migration

The existing six-sample `sample_shards/shard_000.npz` uses the old 128-column
feature contract. It is archived before the next collection and is not used for
surrogate or SBI training. The replacement shard is created only after the
five-feature CP0 path passes smoke validation.

## Validation

Tests must prove that CP0 with the active two-rate protocol reaches the R_50
path without legacy-key access, simulation and experimental extraction emit five
features per checkpoint, clipping preserves this dimensionality, and weighted
loss uses the five required terms. Existing no-PUL and two-rate RPT tests remain
green.
