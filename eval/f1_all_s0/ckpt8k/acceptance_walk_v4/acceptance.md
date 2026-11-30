# Sim2sim acceptance — f1_all_s0_ckpt8k (walk gates of docs/acceptance_plan_walk_run.md)

Overall: **FAIL**

| clip | kind | frames | fall | body mm (lim) | joint rad | flat % L/R (lim) | adduct % | slip drift cm p50/p95 | slip speed m/s | clearance cm pol/ref (min) | cadence pol/ref | speed pol/ref | flight % pol/ref | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3_walk1_weichai_f1_29 | trained | 381/381 | no | 10.0 (50) | 0.021 | 100.0/100.0 (90) (roll x4.40) | 0.00 | 1.1/1.6 (ref 3.6/4.8) | 0.070 | 4.481344630525338 / 5.5 (30mm) | 0.98/0.85 | 0.79/0.80 | 0.0/4.5 | W4 ✗ |
| Male2_B10_turn_left_45_weichai_f1_29 | trained | 299/299 | no | 9.1 (50) | 0.019 | 100.0/100.0 (90) (roll x5.19) | 0.00 | 0.8/41.5 (ref 2.8/3.4) | 0.073 | 4.484501957859362 / 5.5 (30mm) | 0.92/1.09 | 0.77/0.80 | 0.0/3.0 | W4,W6 ✗ |
| Female1_B5_walk_backwards_weichai_f1_29 | trained | 577/577 | no | 8.1 (50) | 0.020 | 100.0/100.0 (90) (roll x4.07) | 0.00 | 0.9/5.9 (ref 0.7/1.8) | 0.043 | 4.251320514321931 / 5.8 (30mm) | 0.82/0.74 | 0.52/0.55 | 0.0/1.9 | W4 ✗ |
| LAFAN_walk_s1_weichai_f1_29 | trained | 398/398 | no | 10.9 (50) | 0.030 | 100.0/100.0 (90) (roll x5.86) | 0.00 | 1.0/2.2 (ref 3.1/3.6) | 0.095 | 5.065687044001712 / 6.5 (30mm) | 0.75/0.82 | 0.53/0.68 | 0.0/4.5 | W4,W8 ✗ |
| LAFAN_slow_walk1_s2_weichai_f1_29 | held-out | 399/399 | no | 15.1 (80) | 0.032 | 100.0/100.0 (90) (roll x2.87) | 0.00 | 3.5/30.0 (ref 4.7/17.3) | 0.082 | 5.129203101246875 / 5.6 (30mm) | 0.44/0.63 | 0.20/0.17 | 0.0/0.0 | W4,W6,W7 ✗ |
| Male2_B9_turn_left_90_weichai_f1_29 | held-out | 251/251 | no | 9.6 (80) | 0.020 | 100.0/100.0 (90) (roll x5.45) | 0.00 | 1.0/16.7 (ref 2.4/18.6) | 0.087 | 4.630602735425665 / 5.6 (30mm) | 1.20/0.99 | 0.78/0.81 | 0.0/0.0 | W4,W6 ✗ |
