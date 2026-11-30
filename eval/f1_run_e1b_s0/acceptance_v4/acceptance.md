# Sim2sim acceptance — f1_run_e1b_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 15.4 (50) | 0.044 | 94.7/100.0 (90) (roll x3.67) | 0.00 | 0.3/0.7 (ref 3.1/4.7) | 0.103 | 11.201557801153234 / 13.7 (40mm) | 1.35/1.18 | 1.50/1.64 | 2.7/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.6 (50) | 0.049 | 100.0/97.9 (90) (roll x3.97) | 0.00 | 1.1/9.1 (ref 3.8/9.0) | 0.193 | 6.462372133328223 / 8.3 (40mm) | 1.30/1.30 | 1.60/1.75 | 4.5/8.4 | R4 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.8 (50) | 0.033 | 100.0/100.0 (90) (roll x5.33) | 0.00 | 1.7/28.9 (ref 2.8/4.7) | 0.125 | 4.798584381408206 / 9.1 (40mm) | 1.42/1.04 | 1.37/1.40 | 2.1/13.0 | R4,R6,R7,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.1 (50) | 0.036 | 100.0/93.6 (90) (roll x3.13) | 0.00 | 1.4/51.1 (ref 2.7/12.2) | 0.046 | 8.667875839564514 / 7.8 (40mm) | 0.94/1.06 | 1.10/1.22 | 5.6/17.4 | R4,R6 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 25.6 (80) | 0.043 | 98.3/98.6 (90) (roll x4.91) | 0.00 | 2.8/4.1 (ref 2.7/3.5) | 0.147 | 6.002009328607685 / 9.1 (40mm) | 1.12/0.98 | 1.10/1.47 | 0.0/17.4 | R4,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 23.8 (80) | 0.049 | 100.0/82.9 (90) (roll x3.97) | 0.00 | 4.9/42.6 (ref 2.1/4.6) | 0.432 | 6.064814735185203 / 7.9 (40mm) | 1.61/1.61 | 1.86/1.97 | 1.3/32.9 | R4,R6,R9 ✗ |
