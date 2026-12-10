# Sim2sim acceptance —  (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 14.2 (50) | 0.038 | 69.2/70.5 (90) | 0.00 | 0.3/0.5 (ref 3.1/4.7) | 0.110 | 11.218264208953173 / 13.7 (40mm) | 1.35/1.18 | 1.51/1.64 | 0.0/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 16.9 (50) | 0.038 | 89.4/84.7 (90) | 0.00 | 0.6/1.6 (ref 3.8/9.0) | 0.176 | 6.703004588501485 / 8.3 (40mm) | 1.30/1.30 | 1.53/1.75 | 0.0/8.4 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.5 (50) | 0.029 | 81.6/80.5 (90) | 0.00 | 1.4/2.4 (ref 2.8/4.7) | 0.119 | 5.578704437782678 / 8.7 (40mm) | 1.04/1.04 | 1.27/1.40 | 1.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 11.9 (50) | 0.033 | 82.0/85.8 (90) | 0.00 | 2.5/45.9 (ref 2.7/12.2) | 0.069 | 7.029751518911803 / 7.8 (40mm) | 1.06/1.06 | 1.07/1.22 | 2.8/17.4 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 16.5 (80) | 0.030 | 80.2/76.1 (90) | 0.00 | 2.0/4.7 (ref 2.7/3.5) | 0.122 | 5.465658286141713 / 8.7 (40mm) | 1.26/0.98 | 1.24/1.47 | 0.0/17.4 | R4,R7,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 19.7 (80) | 0.044 | 67.7/60.8 (90) | 0.00 | 3.3/32.2 (ref 2.1/4.6) | 0.356 | 4.937108192086393 / 7.9 (40mm) | 1.77/1.61 | 1.76/1.97 | 0.0/32.9 | R4,R6,R9 ✗ |
