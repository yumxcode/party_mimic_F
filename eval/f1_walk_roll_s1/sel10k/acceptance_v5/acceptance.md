# Sim2sim acceptance — f1_walk_roll_s1_sel10k (walk gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_walk1_weichai_f1_29 | trained | 381/381 | no | 9.5 (50) | 0.020 | 93.4/99.4 (90) (roll x1.22) | 0.00 | 0.6/15.1 (ref 4.2/5.2) | 0.088 | 3.6006173170717894 / 4.9 (30mm) | 1.31/0.92 | 0.79/0.80 | 0.0/0.0 | W6,W7 ✗ |
| Male2_B10_turn_left_45_weichai_f1_29 | trained | 299/299 | no | 8.2 (50) | 0.017 | 95.8/98.7 (90) (roll x1.44) | 0.00 | 2.1/8.1 (ref 1.8/4.8) | 0.090 | 3.854148784943355 / 4.8 (30mm) | 0.92/0.92 | 0.77/0.80 | 0.0/0.0 | — ✓ |
| Female1_B5_walk_backwards_weichai_f1_29 | trained | 577/577 | no | 7.3 (50) | 0.016 | 97.4/99.7 (90) (roll x1.84) | 0.00 | 2.4/15.6 (ref 1.1/10.0) | 0.076 | 3.7036092136311485 / 4.4 (30mm) | 0.91/0.95 | 0.52/0.55 | 0.0/0.0 | W6 ✗ |
| LAFAN_walk_s1_weichai_f1_29 | trained | 398/398 | no | 9.7 (50) | 0.024 | 99.5/99.5 (90) (roll x1.86) | 0.00 | 0.5/5.2 (ref 3.8/4.7) | 0.128 | 5.0833081714799135 / 5.3 (30mm) | 0.75/0.75 | 0.56/0.68 | 0.0/0.0 | — ✓ |
| LAFAN_slow_walk1_s2_weichai_f1_29 | held-out | 399/399 | no | 18.9 (80) | 0.031 | 74.6/100.0 (90) (roll x1.63) | 0.00 | 17.1/36.3 (ref 6.3/18.6) | 0.124 | 4.986599681968241 / 4.3 (30mm) | 0.25/0.50 | 0.20/0.17 | 0.0/0.0 | W4,W6,W7 ✗ |
| Male2_B9_turn_left_90_weichai_f1_29 | held-out | 251/251 | no | 9.0 (80) | 0.018 | 100.0/85.6 (90) (roll x2.01) | 0.00 | 1.6/33.4 (ref 3.4/33.6) | 0.134 | 3.9455542659235134 / 4.8 (30mm) | 0.90/1.09 | 0.81/0.81 | 0.0/0.0 | W4,W6 ✗ |
