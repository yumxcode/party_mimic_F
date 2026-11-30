# Sim2sim acceptance — f1_all_s0_ckpt8k (run gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LAFAN_run_moderate_s2_weichai_f1_29 | trained | 148/148 | no | 14.2 (50) | 0.039 | 97.4/100.0 (90) (roll x4.15) | 0.00 | 0.3/0.5 (ref 3.1/4.7) | 0.119 | 11.195486956644519 / 13.7 (40mm) | 1.35/1.18 | 1.50/1.64 | 0.0/27.0 | R4,R9 ✗ |
| M2_C13_run_turn_left_135_weichai_f1_29 | trained | 154/154 | no | 18.5 (50) | 0.045 | 100.0/98.0 (90) (roll x4.14) | 0.00 | 1.0/1.8 (ref 3.8/9.0) | 0.204 | 6.6531494709966195 / 8.3 (40mm) | 1.30/1.30 | 1.53/1.75 | 0.0/8.4 | R4,R9 ✗ |
| M2_C4_run_to_walk_weichai_f1_29 | trained | 193/193 | no | 12.5 (50) | 0.029 | 100.0/100.0 (90) (roll x5.35) | 0.00 | 1.4/2.3 (ref 2.8/4.7) | 0.122 | 5.598460800177208 / 8.7 (40mm) | 1.04/1.04 | 1.26/1.40 | 1.0/13.0 | R4,R9 ✗ |
| F1_C14_run_turn_right__90_weichai_f1_29 | trained | 213/213 | no | 12.0 (50) | 0.033 | 100.0/94.1 (90) (roll x3.05) | 0.00 | 2.5/45.9 (ref 2.7/12.2) | 0.069 | 7.029744599857252 / 7.8 (40mm) | 1.06/1.06 | 1.07/1.22 | 2.8/17.4 | R4,R6,R9 ✗ |
| CMU_run_accM_C4_weichai_f1_29 | held-out | 178/178 | no | 16.5 (80) | 0.030 | 98.3/100.0 (90) (roll x5.05) | 0.00 | 2.0/4.7 (ref 2.7/3.5) | 0.122 | 5.465659215836686 / 8.7 (40mm) | 1.26/0.98 | 1.24/1.47 | 0.0/17.4 | R4,R7,R8,R9 ✗ |
| C7_run_backwards_weichai_f1_29 | held-out | 155/155 | no | 19.7 (80) | 0.044 | 100.0/93.8 (90) (roll x3.93) | 0.00 | 2.2/32.1 (ref 2.1/4.6) | 0.354 | 5.377475300376013 / 7.9 (40mm) | 1.61/1.61 | 1.76/1.97 | 0.0/32.9 | R4,R6,R9 ✗ |
