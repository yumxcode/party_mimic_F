# Sim2sim acceptance — f1_all_wd_24k_s0_sel16k (walk gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_walk1_weichai_f1_29 | trained | 381/381 | no | 9.8 (50) | 0.019 | 97.7/100.0 (90) (roll x1.25) | 0.00 | 1.1/16.2 (ref 4.2/5.2) | 0.092 | 3.495666524226547 / 4.9 (30mm) | 1.25/0.92 | 0.79/0.80 | 0.0/0.0 | W6,W7 ✗ |
| Male2_B10_turn_left_45_weichai_f1_29 | trained | 299/299 | no | 8.5 (50) | 0.017 | 97.3/99.3 (90) (roll x1.46) | 0.00 | 1.4/46.2 (ref 1.8/4.8) | 0.100 | 3.965302539447367 / 4.8 (30mm) | 0.84/0.92 | 0.76/0.80 | 0.0/0.0 | W6 ✗ |
| Female1_B5_walk_backwards_weichai_f1_29 | trained | 577/577 | no | 7.7 (50) | 0.016 | 97.7/99.3 (90) (roll x1.91) | 0.00 | 3.0/17.8 (ref 1.1/10.0) | 0.075 | 3.73024478572478 / 4.4 (30mm) | 0.87/0.95 | 0.52/0.55 | 0.0/0.0 | W6 ✗ |
| LAFAN_walk_s1_weichai_f1_29 | trained | 398/398 | no | 9.7 (50) | 0.023 | 100.0/100.0 (90) (roll x1.84) | 0.00 | 0.5/10.0 (ref 3.8/4.7) | 0.125 | 4.9218478967227055 / 5.3 (30mm) | 0.75/0.75 | 0.55/0.68 | 0.0/0.0 | — ✓ |
| LAFAN_slow_walk1_s2_weichai_f1_29 | held-out | 399/399 | no | 15.3 (80) | 0.030 | 59.1/99.6 (90) (roll x2.83) | 0.00 | 23.2/30.9 (ref 0.3/0.4) | 0.092 | 4.046157575542245 / 6.8 (30mm) | 0.25/0.56 | 0.20/0.17 | 0.0/16.0 | W4,W6,W7 ✗ |
| Male2_B9_turn_left_90_weichai_f1_29 | held-out | 251/251 | no | 9.2 (80) | 0.018 | 100.0/89.5 (90) (roll x2.01) | 0.00 | 1.6/34.0 (ref 3.4/33.6) | 0.148 | 3.8696616773072865 / 4.8 (30mm) | 0.90/1.09 | 0.78/0.81 | 0.0/0.0 | W4,W6 ✗ |
