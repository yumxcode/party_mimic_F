# Sim2sim acceptance — f1_all_roll_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 14.3 (50) | 0.038 | 87.5/100.0 (90) (roll x3.41) | 0.00 | 0.3/0.7 (ref 3.2/4.3) | 0.115 | 11.199700951666417 / 13.5 (40mm) | 1.35/1.35 | 1.41/1.64 | 0.0/17.6 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.5 (50) | 0.047 | 100.0/78.2 (90) (roll x1.80) | 0.00 | 1.2/2.5 (ref 3.9/8.8) | 0.191 | 6.6845915873109325 / 7.7 (40mm) | 1.30/1.30 | 1.51/1.75 | 2.6/5.2 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.6 (50) | 0.030 | 100.0/97.7 (90) (roll x2.40) | 0.00 | 2.4/7.5 (ref 3.2/5.2) | 0.167 | 5.286111764789106 / 8.3 (40mm) | 1.17/1.04 | 1.28/1.40 | 0.0/6.7 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.3 (50) | 0.037 | 93.7/90.3 (90) (roll x2.27) | 0.00 | 1.8/48.0 (ref 3.2/22.0) | 0.064 | 6.0586913005899685 / 8.6 (40mm) | 1.06/0.94 | 1.08/1.22 | 1.9/10.8 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 16.0 (80) | 0.032 | 97.0/95.9 (90) (roll x2.03) | 0.00 | 1.3/4.0 (ref 3.4/7.5) | 0.146 | 5.214603123827047 / 7.6 (40mm) | 1.12/1.12 | 1.24/1.47 | 0.0/6.2 | R4,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 19.1 (80) | 0.043 | 91.7/82.4 (90) (roll x2.72) | 0.00 | 6.5/38.1 (ref 2.1/4.0) | 0.448 | 5.365028000150125 / 7.5 (40mm) | 1.61/1.61 | 1.71/1.97 | 0.0/12.3 | R4,R6,R9 ✗ |
