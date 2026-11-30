# Sim2sim acceptance — f1_all_e6b_s0 (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 13.1 (50) | 0.037 | 66.7/76.6 (90) | 0.00 | 0.3/0.8 (ref 3.1/4.7) | 0.118 | 11.343180244183584 / 13.7 (40mm) | 1.35/1.18 | 1.39/1.64 | 1.4/27.0 | R4,R8,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 20.4 (50) | 0.054 | 88.6/80.7 (90) | 0.00 | 2.3/13.8 (ref 3.8/9.0) | 0.239 | 6.183791021807008 / 8.3 (40mm) | 1.30/1.30 | 1.53/1.75 | 3.9/8.4 | R4,R6 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 13.5 (50) | 0.031 | 75.5/78.3 (90) | 0.00 | 1.9/2.9 (ref 2.8/4.7) | 0.150 | 6.306508752643772 / 9.1 (40mm) | 1.04/1.04 | 1.27/1.40 | 0.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.0 (50) | 0.032 | 82.4/84.2 (90) | 0.00 | 0.7/48.0 (ref 2.7/12.2) | 0.051 | 7.572637180558009 / 7.8 (40mm) | 0.94/1.06 | 1.05/1.22 | 3.3/17.4 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 18.0 (80) | 0.033 | 80.4/70.1 (90) | 0.00 | 1.8/5.9 (ref 2.7/3.5) | 0.113 | 5.580703167003452 / 9.1 (40mm) | 1.26/0.98 | 1.24/1.47 | 0.0/17.4 | R4,R7,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 19.6 (80) | 0.043 | 72.2/59.3 (90) | 0.00 | 3.2/33.4 (ref 2.1/4.6) | 0.353 | 5.462431145402102 / 7.9 (40mm) | 1.77/1.61 | 1.74/1.97 | 0.0/32.9 | R4,R6,R9 ✗ |
