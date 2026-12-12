
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| status | ok | ok | ok | ok |
| tracking | 0.0442 / 14.4 / 0.0569 | 0.0500 / 16.9 / 0.0670 | 0.0544 / 19.0 / 0.0745 | 0.0588 / 19.2 / 0.0917 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| end forward cm (frame-0 heading) | -8.80 | -1.66 | -4.18 | -11.52 |
| end lateral cm | -2.14 | -2.90 | -0.32 | -9.23 |
| end norm cm | 9.06 | 3.34 | 4.19 | 14.76 |
| mean norm cm | 4.06 | 5.07 | 4.58 | 8.51 |
| velocity bias forward cm/s (current heading) | 0.92 | -0.27 | -1.20 | 2.25 |
| velocity bias lateral cm/s | -0.46 | -1.08 | -0.95 | -0.87 |
| per-step forward drift cm (signed mean) | -0.26 | -0.43 | -0.33 | -0.39 |
| per-step forward drift cm (|mean|) | 1.60 | 1.88 | 1.75 | 1.62 |
| per-step step-length error cm (|mean|) | 1.65 | 1.94 | 2.15 | 1.96 |
| reference step length cm | 6.08 | 6.08 | 6.08 | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| slip per stance cm (mean L/R) | 2.17 | 2.21 | 2.48 | 2.07 |
| slip per stance cm (p90 L/R) | 2.95 | 3.25 | 3.72 | 3.39 |
| slip speed cm/s (force-weighted mean L/R) | 11.0 | 9.6 | 9.6 | 7.4 |
| foot-origin drift per stance cm (mean L/R) | 2.30 | 2.42 | 2.52 | 2.26 |
| share of loaded substeps > 10 cm/s % (L/R) | 11.5 / 14.5 | 12.0 / 15.5 | 15.2 / 12.9 | 11.9 / 11.0 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 14.3 / 81.6 | 16.1 / 78.5 | 11.9 / 65.4 | 8.6 / 52.1 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| CoM u mean | 0.65 | 0.60 | 0.50 | 0.41 |
| CoM u p90 | 1.04 | 0.96 | 0.91 | 0.87 |
| CoM ahead of the toe % | 12.5 | 7.3 | 5.2 | 2.5 |
| CoM on the front quarter % | 42.7 | 38.5 | 32.5 | 25.4 |
| CoM toe margin cm (mean) | 7.17 | 8.05 | 10.12 | 12.11 |
| CoM toe margin cm (min) | -7.66 | -3.20 | -1.78 | -0.93 |
| CoP u mean | 0.77 | 0.77 | 0.77 | 0.75 |
| CoP on the front quarter % | 64.1 | 60.0 | 60.8 | 56.4 |
| steps whose max CoM u exceeds the toe % | 26.3 | 25.0 | 28.6 | 16.7 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |  |  |  |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| single support (frames) | 0.0569 / 7.98 / 0.542 | 0.0670 / 7.73 / 0.561 | 0.0745 / 8.17 / 0.522 | 0.0917 / 7.83 / 0.499 |
| double support (frames) | 0.0576 / 10.38 / 0.385 | 0.0623 / 10.35 / 0.394 | 0.0750 / 12.68 / 0.499 | 0.1093 / 10.59 / 0.404 |
| flight (frames) | 0.0579 / 5.17 / 0.471 | 0.0347 / 5.94 / 0.509 | 0.0856 / 7.02 / 0.518 | 0.1342 / 7.13 / 0.410 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0570 / 8.19 / 0.517 | 0.0656 / 8.11 / 0.539 | 0.0751 / 8.87 / 0.521 | 0.0964 / 8.26 / 0.485 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| -2.0 | ok | ok | ok | ok |
| -1.0 | ok | ok | ok | ok |
| -0.5 | ok | ok | ok | ok |
| -0.25 | ok | ok | ok | ok |
| -0.1 | ok | ok | ok | ok |
| -0.05 | ok | ok | ok | ok |
| -0.02 | ok | ok | ok | ok |
| 0.02 | ok | ok | ok | ok |
| 0.05 | ok | ok | ok | ok |
| 0.1 | ok | ok | ok | ok |
| 0.25 | ok | ok | ok | ok |
| 0.5 | ok | ok | ok | ok |
| 1.0 | ok | ok | ok | ok |
| 2.0 | ok | ok | ok | ok |

**Pitch zero-offset scan: forward velocity bias cm/s (completed runs)**

| pitch bias deg | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| -2.0 | +3.0 | +1.7 | +7.4 | +9.2 |
| -1.0 | +1.8 | +1.4 | +1.6 | +4.4 |
| -0.5 | +1.5 | +0.4 | +0.3 | +3.4 |
| -0.25 | +1.1 | +0.1 | -0.7 | +2.8 |
| -0.1 | +1.1 | -0.4 | -0.8 | +2.4 |
| -0.05 | +1.1 | -0.2 | -1.2 | +2.4 |
| -0.02 | +0.9 | -0.2 | -1.2 | +2.3 |
| 0.02 | +0.9 | -0.3 | -1.2 | +2.2 |
| 0.05 | +0.8 | -0.5 | -1.5 | +2.2 |
| 0.1 | +0.6 | -0.3 | -1.4 | +2.0 |
| 0.25 | +0.6 | -0.7 | -1.3 | +1.9 |
| 0.5 | +0.3 | -0.8 | -1.8 | +1.6 |
| 1.0 | -0.2 | -1.1 | -2.4 | +0.5 |
| 2.0 | -1.6 | -2.0 | -4.1 | -2.0 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| -2.0 | +2.40 / +1.43 | +2.53 / +2.01 | +2.34 / +1.65 | +2.75 / +2.03 |
| -1.0 | +1.37 / +0.14 | +1.35 / +0.05 | +1.11 / -0.13 | +1.47 / +0.10 |
| -0.5 | +0.87 / -0.46 | +0.86 / -0.57 | +0.57 / -0.77 | +0.93 / -0.57 |
| -0.25 | +0.65 / -0.68 | +0.62 / -0.86 | +0.32 / -1.06 | +0.62 / -1.02 |
| -0.1 | +0.48 / -0.87 | +0.47 / -0.99 | +0.16 / -1.28 | +0.47 / -1.21 |
| -0.05 | +0.44 / -0.94 | +0.41 / -1.06 | +0.10 / -1.32 | +0.41 / -1.29 |
| -0.02 | +0.40 / -0.96 | +0.38 / -1.13 | +0.07 / -1.37 | +0.37 / -1.37 |
| 0.02 | +0.35 / -1.02 | +0.34 / -1.17 | +0.03 / -1.43 | +0.33 / -1.42 |
| 0.05 | +0.33 / -1.04 | +0.33 / -1.14 | -0.02 / -1.46 | +0.29 / -1.45 |
| 0.1 | +0.27 / -1.09 | +0.27 / -1.20 | -0.04 / -1.51 | +0.24 / -1.53 |
| 0.25 | +0.11 / -1.29 | +0.10 / -1.38 | -0.21 / -1.68 | +0.08 / -1.74 |
| 0.5 | -0.15 / -1.60 | -0.14 / -1.69 | -0.47 / -1.96 | -0.16 / -2.04 |
| 1.0 | -0.64 / -2.12 | -0.65 / -2.23 | -0.91 / -2.46 | -0.67 / -2.71 |
| 2.0 | -1.64 / -3.21 | -1.68 / -3.39 | -2.06 / -3.82 | -1.65 / -4.08 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| 0.7 | 0.0440 | 0.0491 | 0.0538 | 0.0582 |
| 0.6 | 0.0441 | 0.0488 | 0.0539 | 0.0581 |
| 0.5 | 0.0445 | 0.0493 | 0.0538 | 0.0582 |
| 0.4 | 0.0472 | 0.0502 | 0.0544 | 0.0628 |
| 0.3 | 0.0544 | 0.0558 | 0.0623 | 0.0706 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| 0.7 | 2.34 / 12.1 | 2.39 / 10.6 | 2.54 / 10.3 | 2.20 / 8.1 |
| 0.6 | 2.39 / 13.1 | 2.52 / 11.6 | 2.63 / 10.5 | 2.53 / 8.6 |
| 0.5 | 2.72 / 14.6 | 2.60 / 13.5 | 2.95 / 11.5 | 2.48 / 10.2 |
| 0.4 | 3.25 / 20.5 | 3.14 / 17.2 | 3.17 / 15.3 | 2.76 / 15.4 |
| 0.3 | 4.05 / 37.1 | 4.16 / 29.2 | 4.34 / 28.1 | 4.18 / 27.2 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| 0.56 | ok +0.32 / -1.47 | ok +0.25 / -1.70 | ok -0.06 / -1.92 | ok +0.27 / -1.87 |
| 1.5 | ok +0.18 / -2.45 | ok +0.10 / -2.60 | ok -0.23 / -2.80 | ok +0.22 / -2.50 |
| 2.6 | ok +0.07 / -3.53 | ok -0.05 / -3.62 | ok -0.45 / -3.76 | ok +0.07 / -3.33 |
| 3.2 | ok -0.01 / -4.18 | ok -0.12 / -4.14 | ok -0.58 / -4.39 | ok -0.16 / -4.04 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| real_proxy seed 0 | ok | ok | ok | ok |
| real_proxy seed 1 | ok | ok | ok | ok |
| obs noise seed 0 | ok | ok | ok | ok |
| obs noise seed 1 | ok | ok | ok | ok |
| obs noise seed 2 | ok | ok | ok | ok |
| initial joint perturbation 1e-4 rad, seed 0 | ok | ok | ok | ok |
| initial joint perturbation 1e-4 rad, seed 1 | ok | ok | ok | ok |
| initial joint perturbation 1e-3 rad, seed 0 | ok | ok | ok | ok |
| initial joint perturbation 1e-3 rad, seed 1 | ok | ok | ok | ok |

**Previous deploy reference dance1_subject3_255_706 (15 s): status · joint_err / body err mm / SS ankle err**

| test | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| nominal | ok 0.0332 / 8.8 / 0.0375 | ok 0.0320 / 8.8 / 0.0358 | ok 0.0339 / 9.9 / 0.0418 | ok 0.0343 / 9.9 / 0.0434 |
| pitch bias -1 deg | ok 0.0329 / 11.3 / 0.0334 | ok 0.0321 / 11.4 / 0.0294 | ok 0.0335 / 11.7 / 0.0356 | ok 0.0341 / 12.0 / 0.0368 |
| pitch bias -0.5 deg | ok 0.0328 / 9.2 / 0.0350 | ok 0.0319 / 9.4 / 0.0320 | ok 0.0336 / 10.0 / 0.0385 | ok 0.0338 / 10.1 / 0.0406 |
| pitch bias -0.25 deg | ok 0.0330 / 8.8 / 0.0361 | ok 0.0319 / 8.8 / 0.0341 | ok 0.0338 / 9.8 / 0.0402 | ok 0.0340 / 9.7 / 0.0422 |
| pitch bias +0.25 deg | ok 0.0335 / 9.2 / 0.0389 | ok 0.0323 / 9.2 / 0.0374 | ok 0.0341 / 10.4 / 0.0433 | ok 0.0347 / 10.4 / 0.0450 |
| pitch bias +0.5 deg | ok 0.0339 / 10.1 / 0.0401 | ok 0.0326 / 10.1 / 0.0392 | ok 0.0343 / 11.2 / 0.0454 | ok 0.0351 / 11.3 / 0.0468 |
| pitch bias +1 deg | ok 0.0347 / 12.5 / 0.0442 | ok 0.0334 / 12.4 / 0.0437 | ok 0.0350 / 13.5 / 0.0487 | ok 0.0361 / 13.7 / 0.0494 |
| friction 0.6 | ok 0.0334 / 9.0 / 0.0377 | ok 0.0323 / 8.9 / 0.0359 | ok 0.0345 / 10.1 / 0.0408 | ok 0.0355 / 10.5 / 0.0433 |
| friction 0.4 | ok 0.0339 / 9.5 / 0.0398 | ok 0.0323 / 9.1 / 0.0358 | ok 0.0347 / 10.3 / 0.0426 | ok 0.0365 / 11.0 / 0.0452 |
| backward CoM 2.6 cm | ok 0.0346 / 10.4 / 0.0370 | ok 0.0339 / 10.1 / 0.0335 | ok 0.0356 / 11.2 / 0.0414 | ok 0.0361 / 10.6 / 0.0457 |
| real_proxy seed 0 | ok 0.0346 / 12.3 / 0.0435 | ok 0.0332 / 11.9 / 0.0415 | ok 0.0348 / 12.8 / 0.0448 | ok 0.0362 / 13.3 / 0.0491 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| dance1 nominal | 3.6 / 0.87 · 2.19 / 1.2 | 1.4 / 0.79 · 1.90 / 1.1 | 6.5 / 0.84 · 5.79 / 0.8 | 6.5 / 0.82 · 5.95 / 0.7 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 s0 | C s1 | S1 | S2 |
|---|---|---|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0442 / 14.3 | 249/249 / 0.0501 / 16.7 | 249/249 / 0.0544 / 18.8 | 249/249 / 0.0588 / 19.0 |
| A1–A5 (4 clips) | PASS | PASS | FAIL | FAIL |
| dance1_subject3_255_706 | ✓ A2 8.8 A3 0.0332 A4 98.3/94.0 A5 0.00 | ✓ A2 8.8 A3 0.0320 A4 98.3/97.6 A5 0.00 | ✓ A2 9.8 A3 0.0339 A4 98.3/93.9 A5 0.00 | ✓ A2 9.9 A3 0.0343 A4 98.5/92.7 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0339 A4 98.0/98.2 A5 1.76 | ✓ A2 8.7 A3 0.0343 A4 97.5/98.8 A5 0.00 | ✓ A2 9.2 A3 0.0351 A4 98.7/97.6 A5 0.00 | ✓ A2 9.3 A3 0.0368 A4 98.7/98.2 A5 0.00 |
| dance2_subject4_2835_2925 | ✓ A2 7.9 A3 0.0338 A4 100.0/100.0 A5 0.00 | ✓ A2 7.7 A3 0.0325 A4 100.0/100.0 A5 0.00 | ✓ A2 8.6 A3 0.0340 A4 100.0/100.0 A5 0.00 | ✓ A2 9.1 A3 0.0367 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 | ✓ A2 31.0 A3 0.0542 A4 96.8/97.6 A5 0.00 | ✗ A2 36.8 A3 0.0631 A4 64.1/53.5 A5 0.00 | ✗ A2 42.6 A3 0.0834 A4 53.7/53.9 A5 0.00 |
