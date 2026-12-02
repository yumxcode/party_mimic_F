# Sim2sim acceptance — f1_all_wd_h20ss25_s0_sel10k (walk gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_walk1_weichai_f1_29 | trained | 381/381 | no | 9.0 (50) | 0.019 | 92.5/100.0 (90) (roll x1.38) | 0.00 | 1.3/18.4 (ref 4.2/5.2) | 0.095 | 3.754993019684573 / 4.9 (30mm) | 1.25/0.92 | 0.80/0.80 | 0.0/0.0 | W6,W7 ✗ |
| Male2_B10_turn_left_45_weichai_f1_29 | trained | 299/299 | no | 8.5 (50) | 0.018 | 93.2/97.2 (90) (roll x1.44) | 0.00 | 1.2/5.1 (ref 1.8/4.8) | 0.098 | 4.25589214539062 / 4.8 (30mm) | 0.92/0.92 | 0.79/0.80 | 0.0/0.0 | — ✓ |
| Female1_B5_walk_backwards_weichai_f1_29 | trained | 577/577 | no | 6.9 (50) | 0.017 | 99.6/100.0 (90) (roll x1.90) | 0.00 | 1.1/12.2 (ref 1.1/10.0) | 0.077 | 3.992557284964582 / 4.4 (30mm) | 0.87/0.95 | 0.50/0.55 | 0.0/0.0 | W6 ✗ |
| LAFAN_walk_s1_weichai_f1_29 | trained | 398/398 | no | 10.0 (50) | 0.027 | 100.0/96.2 (90) (roll x1.90) | 0.00 | 0.6/10.2 (ref 3.8/4.7) | 0.132 | 5.481870369205051 / 5.3 (30mm) | 0.75/0.75 | 0.53/0.68 | 0.0/0.0 | — ✓ |
| LAFAN_slow_walk1_s2_weichai_f1_29 | held-out | 399/399 | no | 17.1 (80) | 0.032 | 70.8/96.1 (90) (roll x2.29) | 0.00 | 7.7/29.8 (ref 0.3/0.4) | 0.103 | 4.046157575542245 / 6.8 (30mm) | 0.25/0.56 | 0.21/0.17 | 0.0/16.0 | W4,W6,W7 ✗ |
| Male2_B9_turn_left_90_weichai_f1_29 | held-out | 251/251 | no | 10.1 (80) | 0.020 | 100.0/92.4 (90) (roll x2.02) | 0.00 | 1.7/34.6 (ref 3.4/33.6) | 0.138 | 4.271185063049851 / 4.8 (30mm) | 1.00/1.09 | 0.78/0.81 | 0.0/0.0 | W6 ✗ |
