# MJ1 SBI-centre DFN versus measured CC

All runs use the saved cell centres, Casadi safe, constant SEI and no degradation fitting.
Inference is the conditioning measurement; held_out is the separate repeated CC discharge, not external validation.
The experimental reference is first_observed_not_proven_bol. Each replay starts independently from the saved SBI electrode state; no initial_soc reset or theta clipping is applied.
RMSE uses only common physical time at experimental sample times; no extrapolation or time stretching.
Experimental capacity is canonical CC counter increment (not CC+CV). The 0.5C BOL anchor has no matched measured reference here.

| Cell | Role | RMSE mV | Coverage | Capacity error % |
|---|---|---:|---:|---:|
| 78 | inference | 42.14 | 100.0% | 0.11 |
| 78 | held_out | 49.10 | 100.0% | 0.43 |
| 79 | inference | 41.25 | 99.8% | -0.17 |
| 79 | held_out | 51.19 | 100.0% | 0.15 |
| 82 | inference | 43.65 | 100.0% | 0.22 |
| 82 | held_out | 55.13 | 100.0% | 0.51 |
| 83 | inference | 33.11 | 93.4% | -6.56 |
| 83 | held_out | 37.06 | 93.8% | -6.17 |
| 85 | inference | 52.48 | 92.3% | -7.68 |
| 85 | held_out | 56.33 | 92.5% | -7.47 |
| 86 | inference | 58.03 | 94.8% | -5.16 |
| 86 | held_out | 31.10 | 94.9% | -5.06 |
| 87 | inference | 51.01 | 93.8% | -6.22 |
| 87 | held_out | 47.66 | 94.0% | -5.99 |
| 88 | inference | 68.55 | 91.8% | -8.19 |
| 88 | held_out | 48.01 | 91.9% | -8.08 |
| 89 | inference | 33.63 | 94.6% | -5.38 |
| 89 | held_out | 52.52 | 94.7% | -5.31 |
| 91 | inference | 37.77 | 99.7% | -0.26 |
| 91 | held_out | 42.01 | 99.9% | -0.09 |

## BOL conditioning

| Cell | Anchor Ah | CC Ah | CV Ah | Charge end SOC | Reached 90% | Outcome |
|---|---:|---:|---:|---:|---|---|
| 78 | 3.5469 | 2.8700 | 0.3222 | 90.0% | True | completed_to_10pct_from_90pct |
| 79 | 3.3814 | 2.7818 | 0.2615 | 90.0% | True | completed_to_10pct_from_90pct |
| 82 | 3.5842 | 2.9055 | 0.3203 | 90.0% | True | completed_to_10pct_from_90pct |
| 83 | 3.0755 | 2.7680 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 85 | 3.0996 | 2.7896 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 86 | 3.1542 | 2.8388 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 87 | 3.0743 | 2.7669 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 88 | 3.1331 | 2.8198 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 89 | 3.0792 | 2.7713 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |
| 91 | 3.3731 | 2.8133 | 0.2224 | 90.0% | True | completed_to_10pct_from_90pct |
| shared prior centre (Cell78 protocol) | 3.1668 | 2.8501 | 0.0000 | 90.0% | True | completed_to_10pct_from_90pct |

## Shared prior-centre baseline

Baseline is evaluated on the Cell78 protocol only; it is not a cell-level SBI estimate.

- inference: RMSE 85.08 mV, coverage 96.2%, capacity error -3.80%.
- held_out: RMSE 92.77 mV, coverage 96.5%, capacity error -3.49%.

The experimental CC trace ends near 2.51 V; simulations use the prescribed 2.5 V event.
Casadi safe locates voltage events with a 1e-5 residual offset. Cutoff is recognized from the named event, not a strict float comparison.
All reported voltages/capacities use the saved SBI centres without fitting to either comparison curve.
