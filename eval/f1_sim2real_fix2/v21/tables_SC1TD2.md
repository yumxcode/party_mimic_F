
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 | SC1 | TD2 |
|---|---|---|---|
| status | ok | ok | ok |
| tracking | 0.0442 / 14.4 / 0.0569 | 0.0474 / 16.1 / 0.0599 | 0.0632 / 19.1 / 0.0799 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 | SC1 | TD2 |
|---|---|---|---|
| end forward cm (frame-0 heading) | -8.80 | -8.52 | -11.04 |
| end lateral cm | -2.14 | -3.20 | -15.22 |
| end norm cm | 9.06 | 9.10 | 18.80 |
| mean norm cm | 4.06 | 5.65 | 12.27 |
| velocity bias forward cm/s (current heading) | 0.92 | 1.38 | 1.94 |
| velocity bias lateral cm/s | -0.46 | -1.32 | -0.18 |
| per-step forward drift cm (signed mean) | -0.26 | -0.39 | -0.23 |
| per-step forward drift cm (|mean|) | 1.60 | 1.59 | 1.99 |
| per-step step-length error cm (|mean|) | 1.65 | 2.11 | 1.99 |
| reference step length cm | 6.08 | 6.08 | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 | SC1 | TD2 |
|---|---|---|---|
| slip per stance cm (mean L/R) | 2.17 | 2.47 | 1.93 |
| slip per stance cm (p90 L/R) | 2.95 | 3.84 | 2.74 |
| slip speed cm/s (force-weighted mean L/R) | 11.0 | 9.7 | 10.1 |
| foot-origin drift per stance cm (mean L/R) | 2.30 | 3.22 | 2.13 |
| share of loaded substeps > 10 cm/s % (L/R) | 11.5 / 14.5 | 14.4 / 14.3 | 14.9 / 14.6 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 14.3 / 81.6 | 10.2 / 67.2 | 16.2 / 83.4 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 | SC1 | TD2 |
|---|---|---|---|
| CoM u mean | 0.65 | 0.62 | 0.60 |
| CoM u p90 | 1.04 | 1.01 | 1.11 |
| CoM ahead of the toe % | 12.5 | 11.1 | 14.8 |
| CoM on the front quarter % | 42.7 | 42.1 | 44.4 |
| CoM toe margin cm (mean) | 7.17 | 7.69 | 8.24 |
| CoM toe margin cm (min) | -7.66 | -5.00 | -7.42 |
| CoP u mean | 0.77 | 0.80 | 0.76 |
| CoP on the front quarter % | 64.1 | 60.6 | 57.1 |
| steps whose max CoM u exceeds the toe % | 26.3 | 33.3 | 22.2 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |  |  |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 | SC1 | TD2 |
|---|---|---|---|
| single support (frames) | 0.0569 / 7.98 / 0.542 | 0.0599 / 8.17 / 0.522 | 0.0799 / 7.14 / 0.541 |
| double support (frames) | 0.0576 / 10.38 / 0.385 | 0.0654 / 12.01 / 0.550 | 0.0725 / 10.52 / 0.421 |
| flight (frames) | 0.0579 / 5.17 / 0.471 | 0.0505 / 5.04 / 0.408 | 0.0432 / 4.52 / 0.501 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0570 / 8.19 / 0.517 | 0.0598 / 8.26 / 0.518 | 0.0770 / 7.71 / 0.522 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 | SC1 | TD2 |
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

| pitch bias deg | A22 | SC1 | TD2 |
|---|---|---|---|
| -2.0 | +3.0 | +4.0 | +20.0 |
| -1.0 | +1.8 | +2.1 | +3.4 |
| -0.5 | +1.5 | +1.6 | +2.5 |
| -0.25 | +1.1 | +1.6 | +2.3 |
| -0.1 | +1.1 | +1.4 | +2.0 |
| -0.05 | +1.1 | +1.3 | +2.0 |
| -0.02 | +0.9 | +1.4 | +2.0 |
| 0.02 | +0.9 | +1.4 | +1.9 |
| 0.05 | +0.8 | +1.3 | +1.9 |
| 0.1 | +0.6 | +1.3 | +1.7 |
| 0.25 | +0.6 | +1.3 | +1.4 |
| 0.5 | +0.3 | +0.9 | +1.2 |
| 1.0 | -0.2 | +0.5 | +0.2 |
| 2.0 | -1.6 | -0.8 | -1.1 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 | SC1 | TD2 |
|---|---|---|---|
| -2.0 | +2.40 / +1.43 | +2.63 / +1.95 | +3.18 / +3.64 |
| -1.0 | +1.37 / +0.14 | +1.53 / +0.62 | +1.46 / +0.55 |
| -0.5 | +0.87 / -0.46 | +0.97 / -0.04 | +0.90 / -0.13 |
| -0.25 | +0.65 / -0.68 | +0.67 / -0.32 | +0.64 / -0.42 |
| -0.1 | +0.48 / -0.87 | +0.51 / -0.52 | +0.50 / -0.57 |
| -0.05 | +0.44 / -0.94 | +0.45 / -0.58 | +0.45 / -0.63 |
| -0.02 | +0.40 / -0.96 | +0.43 / -0.61 | +0.41 / -0.68 |
| 0.02 | +0.35 / -1.02 | +0.39 / -0.64 | +0.37 / -0.72 |
| 0.05 | +0.33 / -1.04 | +0.34 / -0.70 | +0.35 / -0.74 |
| 0.1 | +0.27 / -1.09 | +0.28 / -0.76 | +0.28 / -0.81 |
| 0.25 | +0.11 / -1.29 | +0.16 / -0.89 | +0.12 / -1.02 |
| 0.5 | -0.15 / -1.60 | -0.12 / -1.19 | -0.14 / -1.29 |
| 1.0 | -0.64 / -2.12 | -0.65 / -1.81 | -0.66 / -1.90 |
| 2.0 | -1.64 / -3.21 | -1.67 / -2.95 | -1.74 / -3.19 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 | SC1 | TD2 |
|---|---|---|---|
| 0.7 | 0.0440 | 0.0472 | 0.0630 |
| 0.6 | 0.0441 | 0.0478 | 0.0629 |
| 0.5 | 0.0445 | 0.0498 | 0.0630 |
| 0.4 | 0.0472 | 0.0516 | 0.0637 |
| 0.3 | 0.0544 | 0.0647 | 0.0693 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 | SC1 | TD2 |
|---|---|---|---|
| 0.7 | 2.34 / 12.1 | 2.75 / 11.1 | 2.03 / 11.3 |
| 0.6 | 2.39 / 13.1 | 2.61 / 12.3 | 2.22 / 12.2 |
| 0.5 | 2.72 / 14.6 | 2.94 / 14.5 | 2.53 / 13.6 |
| 0.4 | 3.25 / 20.5 | 3.81 / 21.4 | 3.15 / 16.7 |
| 0.3 | 4.05 / 37.1 | 4.46 / 39.3 | 5.25 / 28.4 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 | SC1 | TD2 |
|---|---|---|---|
| 0.56 | ok +0.32 / -1.47 | ok +0.28 / -1.16 | ok +0.25 / -1.30 |
| 1.5 | ok +0.18 / -2.45 | ok +0.13 / -1.90 | ok +0.04 / -2.29 |
| 2.6 | ok +0.07 / -3.53 | ok -0.24 / -3.24 | ok -0.37 / -3.81 |
| 3.2 | ok -0.01 / -4.18 | ok -0.42 / -3.90 | ok -0.65 / -4.74 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 | SC1 | TD2 |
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

| test | A22 | SC1 | TD2 |
|---|---|---|---|
| nominal | ok 0.0332 / 8.8 / 0.0375 | ok 0.0354 / 9.7 / 0.0572 | ok 0.0443 / 10.0 / 0.0406 |
| pitch bias -1 deg | ok 0.0329 / 11.3 / 0.0334 | ok 0.0343 / 11.2 / 0.0503 | ok 0.0437 / 12.3 / 0.0341 |
| pitch bias -0.5 deg | ok 0.0328 / 9.2 / 0.0350 | ok 0.0348 / 9.7 / 0.0537 | ok 0.0440 / 10.4 / 0.0373 |
| pitch bias -0.25 deg | ok 0.0330 / 8.8 / 0.0361 | ok 0.0351 / 9.5 / 0.0554 | ok 0.0441 / 10.0 / 0.0391 |
| pitch bias +0.25 deg | ok 0.0335 / 9.2 / 0.0389 | ok 0.0358 / 10.3 / 0.0587 | ok 0.0445 / 10.3 / 0.0425 |
| pitch bias +0.5 deg | ok 0.0339 / 10.1 / 0.0401 | ok 0.0361 / 11.1 / 0.0594 | ok 0.0448 / 11.1 / 0.0446 |
| pitch bias +1 deg | ok 0.0347 / 12.5 / 0.0442 | ok 0.0368 / 13.2 / 0.0622 | ok 0.0454 / 13.2 / 0.0487 |
| friction 0.6 | ok 0.0334 / 9.0 / 0.0377 | ok 0.0355 / 9.9 / 0.0566 | ok 0.0445 / 10.1 / 0.0402 |
| friction 0.4 | ok 0.0339 / 9.5 / 0.0398 | ok 0.0358 / 10.1 / 0.0572 | ok 0.0448 / 10.4 / 0.0415 |
| backward CoM 2.6 cm | ok 0.0346 / 10.4 / 0.0370 | ok 0.0357 / 10.9 / 0.0511 | ok 0.0447 / 11.2 / 0.0363 |
| real_proxy seed 0 | ok 0.0346 / 12.3 / 0.0435 | ok 0.0365 / 13.2 / 0.0596 | ok 0.0454 / 13.5 / 0.0469 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 | SC1 | TD2 |
|---|---|---|---|
| dance1 nominal | 3.6 / 0.87 · 2.19 / 1.2 | 2.7 / 0.76 · 1.82 / 1.4 | 5.5 / 0.94 · 2.03 / 0.9 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 | SC1 | TD2 |
|---|---|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0442 / 14.3 | 249/249 / 0.0474 / 15.9 | 249/249 / 0.0632 / 18.9 |
| A1–A5 (4 clips) | PASS | FAIL | FAIL |
| dance1_subject3_255_706 | ✓ A2 8.8 A3 0.0332 A4 98.3/94.0 A5 0.00 | ✓ A2 9.7 A3 0.0354 A4 100.0/96.9 A5 0.00 | ✓ A2 10.0 A3 0.0443 A4 98.5/96.0 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0339 A4 98.0/98.2 A5 1.76 | ✓ A2 8.8 A3 0.0352 A4 100.0/98.5 A5 1.09 | ✓ A2 8.9 A3 0.0355 A4 96.6/97.4 A5 1.63 |
| dance2_subject4_2835_2925 | ✓ A2 7.9 A3 0.0338 A4 100.0/100.0 A5 0.00 | ✓ A2 8.3 A3 0.0350 A4 100.0/100.0 A5 0.00 | ✓ A2 8.5 A3 0.0337 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 | ✗ A2 37.3 A3 0.0549 A4 93.3/81.5 A5 0.00 | ✗ A2 45.4 A3 0.0815 A4 86.3/68.8 A5 0.00 |
