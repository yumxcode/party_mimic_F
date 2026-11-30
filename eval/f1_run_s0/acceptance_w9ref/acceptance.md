# Sim2sim acceptance — f1_run_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 15.3 (50) | 0.051 | 63.2/79.7 (90) | 0.00 | 0.3/0.8 (ref 3.0/4.1) | 0.112 | 10.776826079669396 / 13.7 (40mm) | 1.35/1.18 | 1.48/1.64 | 0.0/25.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 137/154 | FELL@136 | 43.4 (50) | 0.194 | 49.2/24.8 (90) | 2.19 | 20.1/42.8 (ref 3.8/7.8) | 0.669 | 8.117483610589632 / 8.2 (40mm) | 0.91/1.30 | 1.58/1.75 | 2.9/8.4 | R1,R4,R6,R7,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 15.2 (50) | 0.059 | 70.3/73.4 (90) | 0.00 | 2.0/7.1 (ref 2.8/4.8) | 0.153 | 5.306940223167356 / 8.6 (40mm) | 1.17/1.04 | 1.37/1.40 | 0.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 13.3 (50) | 0.046 | 82.0/82.1 (90) | 0.47 | 1.0/51.9 (ref 2.9/22.5) | 0.051 | 7.9592902148549864 / 7.8 (40mm) | 0.94/0.94 | 1.11/1.22 | 2.8/16.9 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 25.0 (80) | 0.054 | 78.6/71.5 (90) | 0.00 | 1.5/6.6 (ref 2.7/3.2) | 0.128 | 5.455944140436367 / 8.6 (40mm) | 1.26/0.98 | 1.06/1.47 | 0.0/16.3 | R4,R7,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 22.6 (80) | 0.049 | 72.9/57.7 (90) | 0.00 | 4.3/55.2 (ref 2.1/4.7) | 0.533 | 5.988989840251364 / 7.8 (40mm) | 1.61/1.61 | 1.70/1.97 | 0.0/29.7 | R4,R6,R9 ✗ |
