
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 | D | r2a |
|---|---|---|---|
| status | ok | ok | ok |
| tracking | 0.0442 / 14.4 / 0.0569 | 0.0483 / 15.6 / 0.0612 | 0.0611 / 22.2 / 0.0877 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 | D | r2a |
|---|---|---|---|
| end forward cm (frame-0 heading) | -8.80 | -4.95 | 1.51 |
| end lateral cm | -2.14 | -5.88 | 11.00 |
| end norm cm | 9.06 | 7.69 | 11.11 |
| mean norm cm | 4.06 | 4.35 | 11.92 |
| velocity bias forward cm/s (current heading) | 0.92 | 0.03 | -3.17 |
| velocity bias lateral cm/s | -0.46 | -0.92 | 0.78 |
| per-step forward drift cm (signed mean) | -0.26 | -0.30 | -0.40 |
| per-step forward drift cm (|mean|) | 1.60 | 1.58 | 1.32 |
| per-step step-length error cm (|mean|) | 1.65 | 1.78 | 1.41 |
| reference step length cm | 6.08 | 6.08 | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 | D | r2a |
|---|---|---|---|
| slip per stance cm (mean L/R) | 2.17 | 2.05 | 2.24 |
| slip per stance cm (p90 L/R) | 2.95 | 2.97 | 3.28 |
| slip speed cm/s (force-weighted mean L/R) | 11.0 | 10.0 | 9.8 |
| foot-origin drift per stance cm (mean L/R) | 2.30 | 2.26 | 2.28 |
| share of loaded substeps > 10 cm/s % (L/R) | 11.5 / 14.5 | 12.2 / 14.4 | 11.5 / 11.7 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 14.3 / 81.6 | 16.8 / 79.8 | 13.2 / 70.8 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 | D | r2a |
|---|---|---|---|
| CoM u mean | 0.65 | 0.62 | 0.52 |
| CoM u p90 | 1.04 | 0.99 | 1.01 |
| CoM ahead of the toe % | 12.5 | 9.6 | 10.6 |
| CoM on the front quarter % | 42.7 | 40.2 | 33.9 |
| CoM toe margin cm (mean) | 7.17 | 7.75 | 9.70 |
| CoM toe margin cm (min) | -7.66 | -4.74 | -3.54 |
| CoP u mean | 0.77 | 0.78 | 0.72 |
| CoP on the front quarter % | 64.1 | 62.3 | 59.4 |
| steps whose max CoM u exceeds the toe % | 26.3 | 13.6 | 23.5 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |  |  |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 | D | r2a |
|---|---|---|---|
| single support (frames) | 0.0569 / 7.98 / 0.542 | 0.0612 / 7.97 / 0.534 | 0.0877 / 8.30 / 0.464 |
| double support (frames) | 0.0576 / 10.38 / 0.385 | 0.0629 / 10.00 / 0.393 | 0.0807 / 10.60 / 0.374 |
| flight (frames) | 0.0579 / 5.17 / 0.471 | 0.0535 / 6.33 / 0.403 | 0.0609 / 5.31 / 0.437 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0570 / 8.19 / 0.517 | 0.0612 / 8.23 / 0.510 | 0.0846 / 8.64 / 0.453 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 | D | r2a |
|---|---|---|---|
| -2.0 | ok | ok | ok |
| -1.0 | ok | ok | ok |
| -0.5 | ok | ok | ok |
| -0.25 | ok | ok | ok |
| -0.1 | ok | ok | ok |
| -0.05 | ok | ok | ok |
| -0.02 | ok | ok | ok |
| 0.02 | ok | ok | ok |
| 0.05 | ok | ok | ok |
| 0.1 | ok | ok | ok |
| 0.25 | ok | ok | ok |
| 0.5 | ok | ok | ok |
| 1.0 | ok | ok | ok |
| 2.0 | ok | ok | ok |

**Pitch zero-offset scan: forward velocity bias cm/s (completed runs)**

| pitch bias deg | A22 | D | r2a |
|---|---|---|---|
| -2.0 | +3.0 | +3.7 | +6.3 |
| -1.0 | +1.8 | +1.8 | -1.7 |
| -0.5 | +1.5 | +0.7 | -2.5 |
| -0.25 | +1.1 | +0.3 | -2.9 |
| -0.1 | +1.1 | +0.2 | -3.0 |
| -0.05 | +1.1 | +0.1 | -3.2 |
| -0.02 | +0.9 | +0.1 | -3.2 |
| 0.02 | +0.9 | +0.0 | -3.2 |
| 0.05 | +0.8 | -0.1 | -3.2 |
| 0.1 | +0.6 | -0.0 | -3.4 |
| 0.25 | +0.6 | -0.4 | -3.7 |
| 0.5 | +0.3 | -0.6 | -4.4 |
| 1.0 | -0.2 | -1.4 | -6.1 |
| 2.0 | -1.6 | -2.7 | -8.9 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 | D | r2a |
|---|---|---|---|
| -2.0 | +2.40 / +1.43 | +2.52 / +1.72 | +3.08 / +2.45 |
| -1.0 | +1.37 / +0.14 | +1.37 / -0.01 | +1.33 / -0.03 |
| -0.5 | +0.87 / -0.46 | +0.81 / -0.70 | +0.80 / -0.64 |
| -0.25 | +0.65 / -0.68 | +0.57 / -0.98 | +0.49 / -1.10 |
| -0.1 | +0.48 / -0.87 | +0.42 / -1.13 | +0.31 / -1.36 |
| -0.05 | +0.44 / -0.94 | +0.39 / -1.16 | +0.26 / -1.40 |
| -0.02 | +0.40 / -0.96 | +0.35 / -1.22 | +0.23 / -1.47 |
| 0.02 | +0.35 / -1.02 | +0.31 / -1.22 | +0.18 / -1.51 |
| 0.05 | +0.33 / -1.04 | +0.26 / -1.27 | +0.16 / -1.55 |
| 0.1 | +0.27 / -1.09 | +0.22 / -1.32 | +0.10 / -1.59 |
| 0.25 | +0.11 / -1.29 | +0.07 / -1.48 | -0.02 / -1.72 |
| 0.5 | -0.15 / -1.60 | -0.17 / -1.72 | -0.29 / -2.05 |
| 1.0 | -0.64 / -2.12 | -0.67 / -2.27 | -0.87 / -2.79 |
| 2.0 | -1.64 / -3.21 | -1.68 / -3.36 | -1.98 / -4.18 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 | D | r2a |
|---|---|---|---|
| 0.7 | 0.0440 | 0.0481 | 0.0609 |
| 0.6 | 0.0441 | 0.0479 | 0.0615 |
| 0.5 | 0.0445 | 0.0488 | 0.0619 |
| 0.4 | 0.0472 | 0.0503 | 0.0650 |
| 0.3 | 0.0544 | 0.0555 | 0.0685 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 | D | r2a |
|---|---|---|---|
| 0.7 | 2.34 / 12.1 | 2.16 / 10.9 | 2.45 / 11.1 |
| 0.6 | 2.39 / 13.1 | 2.25 / 11.9 | 2.34 / 11.8 |
| 0.5 | 2.72 / 14.6 | 2.44 / 14.7 | 2.64 / 12.0 |
| 0.4 | 3.25 / 20.5 | 2.93 / 18.9 | 2.82 / 16.6 |
| 0.3 | 4.05 / 37.1 | 4.68 / 28.3 | 3.73 / 24.1 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 | D | r2a |
|---|---|---|---|
| 0.56 | ok +0.32 / -1.47 | ok +0.23 / -1.70 | ok +0.04 / -2.02 |
| 1.5 | ok +0.18 / -2.45 | ok -0.10 / -2.87 | ok -0.17 / -2.76 |
| 2.6 | ok +0.07 / -3.53 | ok -0.53 / -4.34 | ok -0.61 / -4.08 |
| 3.2 | ok -0.01 / -4.18 | ok -0.76 / -5.20 | ok -0.77 / -4.57 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 | D | r2a |
|---|---|---|---|
| real_proxy seed 0 | ok | ok | ok |
| real_proxy seed 1 | ok | ok | ok |
| obs noise seed 0 | ok | ok | ok |
| obs noise seed 1 | ok | ok | ok |
| obs noise seed 2 | ok | ok | ok |
| initial joint perturbation 1e-4 rad, seed 0 | ok | ok | ok |
| initial joint perturbation 1e-4 rad, seed 1 | ok | ok | ok |
| initial joint perturbation 1e-3 rad, seed 0 | ok | ok | ok |
| initial joint perturbation 1e-3 rad, seed 1 | ok | ok | ok |

**Previous deploy reference dance1_subject3_255_706 (15 s): status · joint_err / body err mm / SS ankle err**

| test | A22 | D | r2a |
|---|---|---|---|
| nominal | ok 0.0332 / 8.8 / 0.0375 | ok 0.0356 / 9.5 / 0.0390 | ok 0.0351 / 10.6 / 0.0441 |
| pitch bias -1 deg | ok 0.0329 / 11.3 / 0.0334 | ok 0.0358 / 12.1 / 0.0338 | ok 0.0341 / 11.7 / 0.0373 |
| pitch bias -0.5 deg | ok 0.0328 / 9.2 / 0.0350 | ok 0.0355 / 10.2 / 0.0363 | ok 0.0345 / 10.4 / 0.0401 |
| pitch bias -0.25 deg | ok 0.0330 / 8.8 / 0.0361 | ok 0.0355 / 9.6 / 0.0378 | ok 0.0348 / 10.4 / 0.0414 |
| pitch bias +0.25 deg | ok 0.0335 / 9.2 / 0.0389 | ok 0.0357 / 9.8 / 0.0410 | ok 0.0354 / 11.1 / 0.0463 |
| pitch bias +0.5 deg | ok 0.0339 / 10.1 / 0.0401 | ok 0.0358 / 10.5 / 0.0421 | ok 0.0358 / 11.9 / 0.0484 |
| pitch bias +1 deg | ok 0.0347 / 12.5 / 0.0442 | ok 0.0362 / 12.6 / 0.0464 | ok 0.0368 / 14.1 / 0.0524 |
| friction 0.6 | ok 0.0334 / 9.0 / 0.0377 | ok 0.0357 / 9.7 / 0.0390 | ok 0.0350 / 10.5 / 0.0429 |
| friction 0.4 | ok 0.0339 / 9.5 / 0.0398 | ok 0.0360 / 9.9 / 0.0412 | ok 0.0356 / 10.6 / 0.0441 |
| backward CoM 2.6 cm | ok 0.0346 / 10.4 / 0.0370 | ok 0.0391 / 14.5 / 0.0458 | ok 0.0362 / 11.4 / 0.0430 |
| real_proxy seed 0 | ok 0.0346 / 12.3 / 0.0435 | ok 0.0370 / 13.6 / 0.0504 | ok 0.0361 / 13.8 / 0.0500 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 | D | r2a |
|---|---|---|---|
| dance1 nominal | 3.6 / 0.87 · 2.19 / 1.2 | 0.8 / 0.92 · 2.06 / 1.3 | 1.6 / 0.70 · 2.61 / 0.9 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 | D | r2a |
|---|---|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0442 / 14.3 | 249/249 / 0.0483 / 15.5 | 249/249 / 0.0611 / 22.0 |
| A1–A5 (4 clips) | PASS | PASS | FAIL |
| dance1_subject3_255_706 | ✓ A2 8.8 A3 0.0332 A4 98.3/94.0 A5 0.00 | ✓ A2 9.5 A3 0.0356 A4 94.1/91.8 A5 0.00 | ✓ A2 10.6 A3 0.0351 A4 97.7/92.3 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0339 A4 98.0/98.2 A5 1.76 | ✓ A2 8.5 A3 0.0333 A4 97.9/98.6 A5 0.00 | ✓ A2 9.4 A3 0.0365 A4 98.7/96.5 A5 0.00 |
| dance2_subject4_2835_2925 | ✓ A2 7.9 A3 0.0338 A4 100.0/100.0 A5 0.00 | ✓ A2 8.3 A3 0.0343 A4 100.0/100.0 A5 0.00 | ✓ A2 9.2 A3 0.0366 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 | ✓ A2 33.3 A3 0.0567 A4 97.2/92.8 A5 0.00 | ✗ A2 32.8 A3 0.0561 A4 92.4/83.1 A5 0.00 |
