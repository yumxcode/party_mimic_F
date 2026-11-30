# Sim2sim acceptance — f1_run_s0_ckpt4k (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 14.6 (50) | 0.042 | 66.7/78.2 (90) | 0.00 | 0.3/1.1 (ref 3.0/4.1) | 0.121 | 11.56077686570602 / 13.7 (40mm) | 1.35/1.18 | 1.46/1.64 | 0.0/25.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 20.3 (50) | 0.052 | 87.9/73.6 (90) | 0.00 | 1.1/5.2 (ref 3.8/7.8) | 0.224 | 6.303601111641084 / 8.2 (40mm) | 1.46/1.30 | 1.49/1.75 | 0.0/8.4 | R4,R8,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.2 (50) | 0.031 | 81.0/82.6 (90) | 0.00 | 1.3/2.4 (ref 2.8/4.8) | 0.117 | 5.601520167043445 / 8.6 (40mm) | 1.04/1.04 | 1.33/1.40 | 0.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.1 (50) | 0.036 | 82.6/84.2 (90) | 0.00 | 0.9/53.3 (ref 2.9/22.5) | 0.046 | 7.237928410325073 / 7.8 (40mm) | 0.94/0.94 | 1.05/1.22 | 3.3/16.9 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 22.6 (80) | 0.045 | 80.2/76.1 (90) | 0.00 | 2.2/8.2 (ref 2.7/3.2) | 0.129 | 6.096161275725848 / 8.6 (40mm) | 1.26/0.98 | 1.22/1.47 | 0.0/16.3 | R4,R7,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 22.4 (80) | 0.047 | 70.0/53.8 (90) | 0.00 | 20.1/50.1 (ref 2.1/4.7) | 0.507 | 6.337750686879434 / 7.8 (40mm) | 1.77/1.61 | 1.78/1.97 | 1.3/29.7 | R4,R6,R9 ✗ |
