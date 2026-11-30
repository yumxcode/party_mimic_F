# Sim2sim acceptance — f1_all_e6b_s0_ckpt8k (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 13.7 (50) | 0.037 | 92.5/100.0 (90) (roll x3.71) | 0.00 | 0.4/0.8 (ref 3.1/4.7) | 0.116 | 10.849787831565965 / 13.7 (40mm) | 1.35/1.18 | 1.41/1.64 | 0.0/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 19.4 (50) | 0.050 | 100.0/89.3 (90) (roll x3.82) | 2.60 | 1.3/8.5 (ref 3.8/9.0) | 0.203 | 6.5381391471596535 / 8.3 (40mm) | 1.30/1.30 | 1.50/1.75 | 2.6/8.4 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.7 (50) | 0.030 | 100.0/100.0 (90) (roll x5.28) | 0.00 | 1.3/2.7 (ref 2.8/4.7) | 0.137 | 5.595957581176702 / 9.1 (40mm) | 1.17/1.04 | 1.28/1.40 | 0.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.4 (50) | 0.033 | 100.0/93.5 (90) (roll x2.97) | 0.00 | 0.9/47.7 (ref 2.7/12.2) | 0.048 | 7.273546541084946 / 7.8 (40mm) | 0.94/1.06 | 1.05/1.22 | 3.3/17.4 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 16.8 (80) | 0.031 | 96.4/97.1 (90) (roll x4.96) | 0.00 | 1.9/3.5 (ref 2.7/3.5) | 0.110 | 6.40425874573016 / 9.1 (40mm) | 1.12/0.98 | 1.25/1.47 | 0.0/17.4 | R4,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 18.5 (80) | 0.043 | 93.6/93.1 (90) (roll x2.77) | 0.00 | 1.5/36.5 (ref 2.1/4.6) | 0.340 | 4.737805308287624 / 7.9 (40mm) | 1.94/1.61 | 1.74/1.97 | 0.0/32.9 | R4,R6,R9 ✗ |
