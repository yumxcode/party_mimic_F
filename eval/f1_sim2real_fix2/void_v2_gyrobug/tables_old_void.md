
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 |
|---|---|
| status | ok |
| tracking | 0.0444 / 14.4 / 0.0579 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 |
|---|---|
| end forward cm (frame-0 heading) | -8.59 |
| end lateral cm | -3.31 |
| end norm cm | 9.20 |
| mean norm cm | 4.44 |
| velocity bias forward cm/s (current heading) | 1.00 |
| velocity bias lateral cm/s | -0.29 |
| per-step forward drift cm (signed mean) | -0.26 |
| per-step forward drift cm (|mean|) | 1.62 |
| per-step step-length error cm (|mean|) | 1.63 |
| reference step length cm | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 |
|---|---|
| slip per stance cm (mean L/R) | 2.24 |
| slip per stance cm (p90 L/R) | 3.05 |
| slip speed cm/s (force-weighted mean L/R) | 11.1 |
| foot-origin drift per stance cm (mean L/R) | 2.26 |
| share of loaded substeps > 10 cm/s % (L/R) | 12.8 / 15.3 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 15.2 / 80.1 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 |
|---|---|
| CoM u mean | 0.64 |
| CoM u p90 | 1.02 |
| CoM ahead of the toe % | 11.2 |
| CoM on the front quarter % | 40.8 |
| CoM toe margin cm (mean) | 7.29 |
| CoM toe margin cm (min) | -7.45 |
| CoP u mean | 0.77 |
| CoP on the front quarter % | 63.8 |
| steps whose max CoM u exceeds the toe % | 21.1 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 |
|---|---|
| single support (frames) | 0.0579 / 7.93 / 0.540 |
| double support (frames) | 0.0574 / 10.50 / 0.374 |
| flight (frames) | 0.0545 / 5.20 / 0.471 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0576 / 8.15 / 0.516 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 |
|---|---|
| -2.0 | FELL@113 |
| -1.0 | FELL@123 |
| -0.5 | FELL@123 |
| -0.25 | FELL@247 |
| -0.1 | FELL@137 |
| -0.05 | n/a |
| -0.02 | n/a |
| 0.02 | n/a |
| 0.05 | n/a |
| 0.1 | FELL@181 |
| 0.25 | FELL@128 |
| 0.5 | ok |
| 1.0 | ok |
| 2.0 | FELL@172 |

**Pitch zero-offset scan: forward velocity bias cm/s (completed runs)**

| pitch bias deg | A22 |
|---|---|
| -2.0 | FELL@113 |
| -1.0 | FELL@123 |
| -0.5 | FELL@123 |
| -0.25 | FELL@247 |
| -0.1 | FELL@137 |
| -0.05 | n/a |
| -0.02 | n/a |
| 0.02 | n/a |
| 0.05 | n/a |
| 0.1 | FELL@181 |
| 0.25 | FELL@128 |
| 0.5 | +29.3 |
| 1.0 | +0.8 |
| 2.0 | FELL@172 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 |
|---|---|
| -2.0 | FELL@113 |
| -1.0 | FELL@123 |
| -0.5 | FELL@123 |
| -0.25 | FELL@247 |
| -0.1 | FELL@137 |
| -0.05 | n/a |
| -0.02 | n/a |
| 0.02 | n/a |
| 0.05 | n/a |
| 0.1 | FELL@181 |
| 0.25 | FELL@128 |
| 0.5 | +5.37 / +5.36 |
| 1.0 | -0.18 / -2.73 |
| 2.0 | FELL@172 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 |
|---|---|
| 0.7 | 0.0439 |
| 0.6 | 0.0441 |
| 0.5 | 0.0447 |
| 0.4 | 0.0479 |
| 0.3 | 0.0563 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 |
|---|---|
| 0.7 | 2.38 / 12.2 |
| 0.6 | 2.38 / 13.1 |
| 0.5 | 2.85 / 14.7 |
| 0.4 | 3.57 / 21.6 |
| 0.3 | 4.52 / 39.5 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 |
|---|---|
| 0.56 | FELL@247 |
| 1.5 | FELL@124 |
| 2.6 | FELL@79 |
| 3.2 | FELL@86 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 |
|---|---|
| real_proxy seed 0 | FELL@49 |
| real_proxy seed 1 | FELL@72 |
| obs noise seed 0 | n/a |
| obs noise seed 1 | n/a |
| obs noise seed 2 | n/a |
| initial joint perturbation 1e-4 rad, seed 0 | n/a |
| initial joint perturbation 1e-4 rad, seed 1 | n/a |
| initial joint perturbation 1e-3 rad, seed 0 | n/a |
| initial joint perturbation 1e-3 rad, seed 1 | n/a |

**Previous deploy reference dance1_subject3_255_706 (15 s): status · joint_err / body err mm / SS ankle err**

| test | A22 |
|---|---|
| nominal | ok 0.0333 / 8.9 / 0.0376 |
| pitch bias -1 deg | FELL@623 |
| pitch bias -0.5 deg | FELL@601 |
| pitch bias -0.25 deg | ok 0.0592 / 42.6 / 0.0887 |
| pitch bias +0.25 deg | ok 0.0579 / 41.2 / 0.0786 |
| pitch bias +0.5 deg | FELL@596 |
| pitch bias +1 deg | FELL@602 |
| friction 0.6 | ok 0.0335 / 9.1 / 0.0378 |
| friction 0.4 | ok 0.0339 / 9.6 / 0.0390 |
| backward CoM 2.6 cm | FELL@665 |
| real_proxy seed 0 | FELL@44 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 |
|---|---|
| dance1 nominal | 3.8 / 0.82 · 2.38 / 1.3 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 |
|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0444 / 14.3 |
| A1–A5 (4 clips) | PASS |
| dance1_subject3_255_706 | ✓ A2 8.9 A3 0.0333 A4 98.3/94.5 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0340 A4 97.9/98.2 A5 1.36 |
| dance2_subject4_2835_2925 | ✓ A2 8.0 A3 0.0338 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 |
