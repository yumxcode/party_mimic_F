
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 | T0 | T1 |
|---|---|---|---|
| status | ok | ok | ok |
| tracking | 0.0442 / 14.4 / 0.0569 | 0.0446 / 14.2 / 0.0591 | 0.0486 / 16.0 / 0.0646 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 | T0 | T1 |
|---|---|---|---|
| end forward cm (frame-0 heading) | -8.80 | -9.46 | -5.83 |
| end lateral cm | -2.14 | -0.22 | -0.25 |
| end norm cm | 9.06 | 9.46 | 5.84 |
| mean norm cm | 4.06 | 3.51 | 4.08 |
| velocity bias forward cm/s (current heading) | 0.92 | 0.45 | 0.08 |
| velocity bias lateral cm/s | -0.46 | -1.88 | -2.30 |
| per-step forward drift cm (signed mean) | -0.26 | -0.12 | -0.46 |
| per-step forward drift cm (|mean|) | 1.60 | 1.72 | 1.76 |
| per-step step-length error cm (|mean|) | 1.65 | 1.70 | 1.78 |
| reference step length cm | 6.08 | 6.08 | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 | T0 | T1 |
|---|---|---|---|
| slip per stance cm (mean L/R) | 2.17 | 2.16 | 2.32 |
| slip per stance cm (p90 L/R) | 2.95 | 2.87 | 3.57 |
| slip speed cm/s (force-weighted mean L/R) | 11.0 | 10.7 | 9.4 |
| foot-origin drift per stance cm (mean L/R) | 2.30 | 2.42 | 2.93 |
| share of loaded substeps > 10 cm/s % (L/R) | 11.5 / 14.5 | 12.1 / 15.9 | 13.0 / 16.7 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 14.3 / 81.6 | 14.9 / 81.0 | 14.6 / 85.5 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 | T0 | T1 |
|---|---|---|---|
| CoM u mean | 0.65 | 0.65 | 0.63 |
| CoM u p90 | 1.04 | 1.03 | 0.96 |
| CoM ahead of the toe % | 12.5 | 13.7 | 8.7 |
| CoM on the front quarter % | 42.7 | 45.3 | 40.3 |
| CoM toe margin cm (mean) | 7.17 | 7.11 | 7.55 |
| CoM toe margin cm (min) | -7.66 | -7.81 | -7.26 |
| CoP u mean | 0.77 | 0.79 | 0.78 |
| CoP on the front quarter % | 64.1 | 64.7 | 59.2 |
| steps whose max CoM u exceeds the toe % | 26.3 | 31.6 | 26.3 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |  |  |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 | T0 | T1 |
|---|---|---|---|
| single support (frames) | 0.0569 / 7.98 / 0.542 | 0.0591 / 8.42 / 0.558 | 0.0646 / 7.76 / 0.538 |
| double support (frames) | 0.0576 / 10.38 / 0.385 | 0.0605 / 11.00 / 0.398 | 0.0615 / 10.00 / 0.389 |
| flight (frames) | 0.0579 / 5.17 / 0.471 | 0.0599 / 5.23 / 0.511 | 0.0382 / 5.03 / 0.488 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0570 / 8.19 / 0.517 | 0.0594 / 8.66 / 0.533 | 0.0631 / 8.06 / 0.513 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 | T0 | T1 |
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

| pitch bias deg | A22 | T0 | T1 |
|---|---|---|---|
| -2.0 | +3.0 | -0.5 | +0.9 |
| -1.0 | +1.8 | +0.3 | +1.0 |
| -0.5 | +1.5 | +0.6 | +0.5 |
| -0.25 | +1.1 | +0.3 | +0.3 |
| -0.1 | +1.1 | +0.5 | -0.1 |
| -0.05 | +1.1 | +0.6 | +0.1 |
| -0.02 | +0.9 | +0.5 | +0.0 |
| 0.02 | +0.9 | +0.6 | -0.0 |
| 0.05 | +0.8 | +0.5 | -0.1 |
| 0.1 | +0.6 | +0.5 | -0.2 |
| 0.25 | +0.6 | +0.5 | -0.6 |
| 0.5 | +0.3 | +0.8 | -0.8 |
| 1.0 | -0.2 | +0.9 | -1.1 |
| 2.0 | -1.6 | +1.5 | -1.8 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 | T0 | T1 |
|---|---|---|---|
| -2.0 | +2.40 / +1.43 | +0.74 / -0.39 | +2.05 / +1.15 |
| -1.0 | +1.37 / +0.14 | +0.58 / -0.65 | +1.22 / -0.08 |
| -0.5 | +0.87 / -0.46 | +0.55 / -0.68 | +0.87 / -0.48 |
| -0.25 | +0.65 / -0.68 | +0.58 / -0.66 | +0.68 / -0.69 |
| -0.1 | +0.48 / -0.87 | +0.56 / -0.71 | +0.61 / -0.77 |
| -0.05 | +0.44 / -0.94 | +0.61 / -0.65 | +0.56 / -0.84 |
| -0.02 | +0.40 / -0.96 | +0.59 / -0.66 | +0.55 / -0.86 |
| 0.02 | +0.35 / -1.02 | +0.60 / -0.65 | +0.51 / -0.92 |
| 0.05 | +0.33 / -1.04 | +0.62 / -0.62 | +0.49 / -0.95 |
| 0.1 | +0.27 / -1.09 | +0.61 / -0.64 | +0.45 / -1.02 |
| 0.25 | +0.11 / -1.29 | +0.61 / -0.64 | +0.34 / -1.16 |
| 0.5 | -0.15 / -1.60 | +0.60 / -0.69 | +0.17 / -1.35 |
| 1.0 | -0.64 / -2.12 | +0.57 / -0.75 | -0.21 / -1.80 |
| 2.0 | -1.64 / -3.21 | +0.37 / -1.09 | -1.00 / -2.65 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 | T0 | T1 |
|---|---|---|---|
| 0.7 | 0.0440 | 0.0445 | 0.0479 |
| 0.6 | 0.0441 | 0.0447 | 0.0481 |
| 0.5 | 0.0445 | 0.0452 | 0.0482 |
| 0.4 | 0.0472 | 0.0476 | 0.0496 |
| 0.3 | 0.0544 | 0.0543 | 0.0558 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 | T0 | T1 |
|---|---|---|---|
| 0.7 | 2.34 / 12.1 | 2.34 / 11.7 | 2.31 / 10.4 |
| 0.6 | 2.39 / 13.1 | 2.17 / 12.7 | 2.53 / 11.7 |
| 0.5 | 2.72 / 14.6 | 2.58 / 14.7 | 3.12 / 14.3 |
| 0.4 | 3.25 / 20.5 | 3.33 / 20.4 | 3.24 / 18.3 |
| 0.3 | 4.05 / 37.1 | 4.48 / 42.0 | 4.43 / 26.8 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 | T0 | T1 |
|---|---|---|---|
| 0.56 | ok +0.32 / -1.47 | ok +0.62 / -1.03 | ok +0.47 / -1.52 |
| 1.5 | ok +0.18 / -2.45 | ok +0.54 / -1.84 | ok +0.38 / -2.32 |
| 2.6 | ok +0.07 / -3.53 | ok +0.48 / -2.75 | ok +0.23 / -3.35 |
| 3.2 | ok -0.01 / -4.18 | ok +0.39 / -3.41 | ok +0.14 / -3.95 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 | T0 | T1 |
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

| test | A22 | T0 | T1 |
|---|---|---|---|
| nominal | ok 0.0332 / 8.8 / 0.0375 | ok 0.0338 / 9.3 / 0.0392 | ok 0.0326 / 9.0 / 0.0370 |
| pitch bias -1 deg | ok 0.0329 / 11.3 / 0.0334 | ok 0.0340 / 9.4 / 0.0385 | ok 0.0320 / 9.3 / 0.0349 |
| pitch bias -0.5 deg | ok 0.0328 / 9.2 / 0.0350 | ok 0.0339 / 9.4 / 0.0389 | ok 0.0323 / 9.1 / 0.0359 |
| pitch bias -0.25 deg | ok 0.0330 / 8.8 / 0.0361 | ok 0.0338 / 9.3 / 0.0390 | ok 0.0325 / 9.0 / 0.0368 |
| pitch bias +0.25 deg | ok 0.0335 / 9.2 / 0.0389 | ok 0.0338 / 9.2 / 0.0390 | ok 0.0328 / 9.1 / 0.0378 |
| pitch bias +0.5 deg | ok 0.0339 / 10.1 / 0.0401 | ok 0.0339 / 9.2 / 0.0388 | ok 0.0330 / 9.3 / 0.0383 |
| pitch bias +1 deg | ok 0.0347 / 12.5 / 0.0442 | ok 0.0340 / 9.3 / 0.0391 | ok 0.0334 / 9.7 / 0.0398 |
| friction 0.6 | ok 0.0334 / 9.0 / 0.0377 | ok 0.0337 / 9.4 / 0.0383 | ok 0.0327 / 9.0 / 0.0386 |
| friction 0.4 | ok 0.0339 / 9.5 / 0.0398 | ok 0.0340 / 9.5 / 0.0391 | ok 0.0329 / 9.1 / 0.0369 |
| backward CoM 2.6 cm | ok 0.0346 / 10.4 / 0.0370 | ok 0.0353 / 10.0 / 0.0357 | ok 0.0353 / 10.1 / 0.0347 |
| real_proxy seed 0 | ok 0.0346 / 12.3 / 0.0435 | ok 0.0347 / 11.1 / 0.0408 | ok 0.0339 / 11.4 / 0.0412 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 | T0 | T1 |
|---|---|---|---|
| dance1 nominal | 3.6 / 0.87 · 2.19 / 1.2 | 4.0 / 0.99 · 1.90 / 1.1 | 1.3 / 0.78 · 2.12 / 1.0 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 | T0 | T1 |
|---|---|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0442 / 14.3 | 249/249 / 0.0446 / 14.1 | 249/249 / 0.0486 / 15.9 |
| A1–A5 (4 clips) | PASS | FAIL | FAIL |
| dance1_subject3_255_706 | ✓ A2 8.8 A3 0.0332 A4 98.3/94.0 A5 0.00 | ✓ A2 9.2 A3 0.0338 A4 98.4/96.3 A5 0.00 | ✓ A2 9.0 A3 0.0326 A4 98.0/97.9 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0339 A4 98.0/98.2 A5 1.76 | ✓ A2 8.8 A3 0.0349 A4 96.4/98.2 A5 0.00 | ✓ A2 8.6 A3 0.0344 A4 96.2/97.8 A5 0.00 |
| dance2_subject4_2835_2925 | ✓ A2 7.9 A3 0.0338 A4 100.0/100.0 A5 0.00 | ✓ A2 8.0 A3 0.0330 A4 100.0/100.0 A5 0.00 | ✓ A2 8.7 A3 0.0352 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 | ✗ A2 39.2 A3 0.0527 A4 77.1/49.8 A5 0.00 | ✗ A2 35.1 A3 0.0508 A4 89.6/100.0 A5 0.00 |
