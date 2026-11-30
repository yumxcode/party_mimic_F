# Sim2sim acceptance — f1_run_v7_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 15.0 (50) | 0.040 | 64.7/73.4 (90) | 0.00 | 0.2/0.7 (ref 3.1/4.7) | 0.132 | 11.104679202257387 / 13.7 (40mm) | 1.35/1.18 | 1.50/1.64 | 1.4/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 19.2 (50) | 0.048 | 85.7/80.5 (90) | 0.00 | 1.2/14.9 (ref 3.8/9.0) | 0.237 | 6.271310187096294 / 8.3 (40mm) | 1.30/1.30 | 1.64/1.75 | 5.8/8.4 | R4,R6 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.4 (50) | 0.031 | 78.2/82.1 (90) | 0.00 | 1.4/2.7 (ref 2.8/4.7) | 0.115 | 4.676620032422763 / 8.7 (40mm) | 1.17/1.04 | 1.36/1.40 | 1.0/13.0 | R4,R7,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 212/213 | FELL@211 | 14.0 (50) | 0.041 | 81.2/85.0 (90) | 0.00 | 1.8/51.3 (ref 2.7/12.2) | 0.041 | 7.4746871134838795 / 7.8 (40mm) | 0.94/1.06 | 1.11/1.22 | 3.8/17.4 | R1,R4,R6 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 23.0 (80) | 0.044 | 85.8/81.9 (90) | 0.00 | 2.4/3.3 (ref 2.7/3.5) | 0.116 | 5.764356350820113 / 8.7 (40mm) | 1.12/0.98 | 1.06/1.47 | 0.0/17.4 | R4,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 22.3 (80) | 0.048 | 73.0/62.6 (90) | 0.00 | 1.9/61.5 (ref 2.1/4.6) | 0.420 | 5.58082047369772 / 7.9 (40mm) | 1.61/1.61 | 1.60/1.97 | 0.0/32.9 | R4,R6,R8,R9 ✗ |
