# Sim2sim acceptance — f1_all_e6b_s0_ckpt8k (walk gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_walk1_weichai_f1_29 | trained | 381/381 | no | 9.9 (50) | 0.022 | 98.6/100.0 (90) (roll x4.79) | 0.00 | 1.1/2.2 (ref 3.6/4.8) | 0.069 | 4.51610776184382 / 5.5 (30mm) | 0.92/0.85 | 0.79/0.80 | 0.0/4.5 | W4 ✗ |
| Male2_B10_turn_left_45_weichai_f1_29 | trained | 299/299 | no | 8.8 (50) | 0.020 | 99.3/100.0 (90) (roll x4.75) | 0.00 | 0.8/3.7 (ref 2.8/3.4) | 0.066 | 4.4879664920610045 / 5.5 (30mm) | 1.00/1.09 | 0.78/0.80 | 0.0/3.0 | W4 ✗ |
| Female1_B5_walk_backwards_weichai_f1_29 | trained | 577/577 | no | 7.9 (50) | 0.021 | 100.0/100.0 (90) (roll x4.21) | 0.00 | 0.9/2.2 (ref 0.7/1.8) | 0.049 | 4.2075244090388875 / 5.8 (30mm) | 0.78/0.74 | 0.53/0.55 | 0.0/1.9 | W4 ✗ |
| LAFAN_walk_s1_weichai_f1_29 | trained | 398/398 | no | 11.2 (50) | 0.030 | 100.0/100.0 (90) (roll x5.78) | 0.00 | 0.7/3.2 (ref 3.1/3.6) | 0.089 | 4.716278903324864 / 6.5 (30mm) | 0.75/0.82 | 0.55/0.68 | 0.0/4.5 | W4 ✗ |
| LAFAN_slow_walk1_s2_weichai_f1_29 | held-out | 399/399 | no | 16.4 (80) | 0.035 | 100.0/100.0 (90) (roll x3.27) | 0.00 | 15.5/42.1 (ref 4.7/17.3) | 0.110 | 5.6399074598614645 / 5.6 (30mm) | 0.38/0.63 | 0.22/0.17 | 0.0/0.0 | W4,W6,W7 ✗ |
| Male2_B9_turn_left_90_weichai_f1_29 | held-out | 251/251 | no | 9.6 (80) | 0.021 | 100.0/100.0 (90) (roll x5.34) | 0.00 | 0.8/15.3 (ref 2.4/18.6) | 0.091 | 4.5985480028500465 / 5.6 (30mm) | 1.29/0.99 | 0.81/0.81 | 0.0/0.0 | W4,W6,W7 ✗ |
