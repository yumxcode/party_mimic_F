# Sim2sim acceptance — f1_run_roll_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 13.8 (50) | 0.041 | 92.5/89.6 (90) (roll x3.20) | 0.00 | 0.3/0.8 (ref 3.2/4.3) | 0.119 | 11.227064758926833 / 13.5 (40mm) | 1.35/1.35 | 1.44/1.64 | 2.7/17.6 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.2 (50) | 0.045 | 98.4/73.2 (90) (roll x1.81) | 0.00 | 0.8/6.9 (ref 3.9/8.8) | 0.237 | 6.539583870731507 / 7.7 (40mm) | 1.30/1.30 | 1.50/1.75 | 1.3/5.2 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.7 (50) | 0.031 | 90.3/97.6 (90) (roll x2.28) | 0.00 | 1.1/5.9 (ref 3.2/5.2) | 0.146 | 4.3810457342994935 / 8.3 (40mm) | 1.30/1.04 | 1.31/1.40 | 0.0/6.7 | R4,R7,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.0 (50) | 0.035 | 91.6/89.3 (90) (roll x2.26) | 0.00 | 1.4/49.0 (ref 3.2/22.0) | 0.068 | 7.595886148990874 / 8.6 (40mm) | 0.94/0.94 | 1.02/1.22 | 2.3/10.8 | R4,R6,R8,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 19.2 (80) | 0.035 | 86.8/98.6 (90) (roll x2.00) | 0.00 | 2.2/4.7 (ref 3.4/7.5) | 0.165 | 5.263179158030669 / 7.6 (40mm) | 1.12/1.12 | 1.17/1.47 | 0.0/6.2 | R4,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 20.5 (80) | 0.044 | 98.1/85.5 (90) (roll x2.51) | 0.00 | 18.3/43.1 (ref 2.1/4.0) | 0.460 | 5.3662017892913525 / 7.5 (40mm) | 1.61/1.61 | 1.67/1.97 | 0.0/12.3 | R4,R6,R8,R9 ✗ |
