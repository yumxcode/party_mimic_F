# Sim2sim acceptance — f1_run_roll_s0_ckpt8k (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 14.4 (50) | 0.039 | 94.7/100.0 (90) (roll x3.46) | 0.00 | 0.3/0.7 (ref 3.2/4.3) | 0.112 | 11.167002632414446 / 13.5 (40mm) | 1.35/1.35 | 1.46/1.64 | 2.7/17.6 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.1 (50) | 0.047 | 100.0/87.9 (90) (roll x1.87) | 0.00 | 0.9/37.3 (ref 3.9/8.8) | 0.278 | 7.251265796968218 / 7.7 (40mm) | 1.14/1.30 | 1.49/1.75 | 0.0/5.2 | R4,R6,R8,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 13.8 (50) | 0.032 | 92.1/100.0 (90) (roll x2.38) | 0.00 | 1.5/7.5 (ref 3.2/5.2) | 0.156 | 4.878983242799969 / 8.3 (40mm) | 1.17/1.04 | 1.30/1.40 | 0.0/6.7 | R4,R7,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.2 (50) | 0.035 | 92.4/85.5 (90) (roll x1.89) | 0.00 | 0.9/42.3 (ref 3.2/22.0) | 0.061 | 7.497223754895094 / 8.6 (40mm) | 1.17/0.94 | 1.08/1.22 | 2.3/10.8 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 19.8 (80) | 0.034 | 94.3/95.8 (90) (roll x2.01) | 0.00 | 2.7/3.7 (ref 3.4/7.5) | 0.166 | 4.6965137735064975 / 7.6 (40mm) | 1.26/1.12 | 1.16/1.47 | 0.0/6.2 | R4,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 22.0 (80) | 0.046 | 96.4/89.5 (90) (roll x2.44) | 0.00 | 16.9/41.9 (ref 2.1/4.0) | 0.443 | 5.180410480095561 / 7.5 (40mm) | 1.61/1.61 | 1.65/1.97 | 0.0/12.3 | R4,R6,R8,R9 ✗ |
