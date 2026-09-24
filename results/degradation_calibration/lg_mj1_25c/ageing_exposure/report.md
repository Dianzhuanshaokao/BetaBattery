# VITO MJ1 25°C inter-RPT ageing exposure and selected R pulses

Charge and discharge Ah use source capacity-counter increments inside each ageing measurement.
Measurement spans and their largest internal sample gaps are separate; no physical cycle count is inferred.
The first valid 30 s discharge pulse in each RPT is defined by adjacent rest-end and pulse-end endpoints.
Pulse SOC is not established by the source. Simulated R still requires a matched pre-pulse P2D state.

| Cell | RPT intervals | Ageing runs | Charge Ah | Discharge Ah | Outside-span days | Max sample gap days | Pre-first runs | Post-last runs | Selected R pulses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 78 | 16 | 18307 | 6452.15 | 6565.12 | 151.2 | 2.66 | 0 | 0 | 17 |
| 79 | 16 | 18354 | 6484.51 | 6596.50 | 151.3 | 2.66 | 0 | 0 | 17 |
| 82 | 16 | 42817 | 7728.09 | 7940.50 | 148.1 | 2.66 | 0 | 0 | 16 |
| 83 | 16 | 40912 | 7259.44 | 7484.72 | 153.8 | 14.00 | 0 | 0 | 17 |
| 85 | 16 | 90643 | 6966.98 | 7312.41 | 146.0 | 17.23 | 0 | 469 | 17 |
| 86 | 10 | 23973 | 1671.96 | 1669.11 | 167.1 | 1.15 | 0 | 0 | 8 |
| 87 | 9 | 22590 | 1565.47 | 1565.29 | 147.8 | 12.58 | 0 | 0 | 10 |
| 88 | 11 | 21828 | 2798.52 | 2800.97 | 137.8 | 11.60 | 0 | 0 | 9 |
| 89 | 8 | 14601 | 1904.67 | 1905.01 | 127.4 | 14.01 | 2777 | 0 | 9 |
| 91 | 14 | 53743 | 2035.70 | 2034.18 | 175.5 | 13.32 | 0 | 0 | 8 |

Total: 132 intervals, 347768 inter-RPT ageing runs, 128 selected pulses. 10 intervals have no ageing run.
Pre-first and post-last ageing exposure is preserved in each cell's outside_runs.csv and excluded from inter-RPT totals.
Cell89 has 381.18 Ah charge and 381.48 Ah discharge before its first RPT; source rpt_id=0 is displayed as RPT1 and is first-observed, not proven pristine BOL.
Cell85 has 4.55 Ah charge and 4.78 Ah discharge after its last RPT.
Each runs.csv row points to a measurement ID and source-row range in the canonical traces.csv named in manifest.json.
