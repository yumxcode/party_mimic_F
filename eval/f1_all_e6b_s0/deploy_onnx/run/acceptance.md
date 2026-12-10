# Sim2sim acceptance —  (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 13.7 (50) | 0.037 | 66.7/75.6 (90) | 0.00 | 0.4/1.0 (ref 3.1/4.7) | 0.099 | 10.83598374701645 / 13.7 (40mm) | 1.35/1.18 | 1.41/1.64 | 0.0/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 17.5 (50) | 0.042 | 87.9/84.8 (90) | 0.00 | 1.0/8.5 (ref 3.8/9.0) | 0.186 | 6.499233693380393 / 8.3 (40mm) | 1.30/1.30 | 1.50/1.75 | 2.6/8.4 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 13.0 (50) | 0.030 | 77.9/81.3 (90) | 0.00 | 1.6/4.9 (ref 2.8/4.7) | 0.141 | 6.231796016067549 / 8.7 (40mm) | 1.17/1.04 | 1.27/1.40 | 0.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.8 (50) | 0.033 | 81.8/83.7 (90) | 0.00 | 1.0/50.0 (ref 2.7/12.2) | 0.053 | 6.721789116790561 / 7.8 (40mm) | 1.06/1.06 | 1.04/1.22 | 3.3/17.4 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 17.0 (80) | 0.031 | 79.4/78.6 (90) | 0.00 | 1.2/2.7 (ref 2.7/3.5) | 0.105 | 6.540782535946558 / 8.7 (40mm) | 1.12/0.98 | 1.25/1.47 | 0.0/17.4 | R4,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 18.8 (80) | 0.043 | 71.8/59.2 (90) | 0.00 | 7.9/37.8 (ref 2.1/4.6) | 0.352 | 4.6894074301508555 / 7.9 (40mm) | 1.77/1.61 | 1.73/1.97 | 0.0/32.9 | R4,R6,R7,R9 ✗ |
