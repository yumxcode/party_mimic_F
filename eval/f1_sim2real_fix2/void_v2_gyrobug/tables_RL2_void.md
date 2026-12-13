
**Nominal (selected dance, deploy graph): success · joint_err rad / local body err mm / single-support ankle err rad**

| policy | A22 | R-L2 |
|---|---|---|
| status | ok | ok |
| tracking | 0.0444 / 14.4 / 0.0579 | 0.0466 / 15.2 / 0.0640 |

**Nominal: horizontal drift vs reference — end norm cm / per-step drift |mean| cm**

| metric | A22 | R-L2 |
|---|---|---|
| end forward cm (frame-0 heading) | -8.59 | -5.05 |
| end lateral cm | -3.31 | -1.98 |
| end norm cm | 9.20 | 5.42 |
| mean norm cm | 4.44 | 3.30 |
| velocity bias forward cm/s (current heading) | 1.00 | 0.19 |
| velocity bias lateral cm/s | -0.29 | -0.67 |
| per-step forward drift cm (signed mean) | -0.26 | -0.28 |
| per-step forward drift cm (|mean|) | 1.62 | 1.64 |
| per-step step-length error cm (|mean|) | 1.63 | 1.79 |
| reference step length cm | 6.08 | 6.08 |

**Nominal: stance-foot slip (contact-point velocity while loaded)**

| metric | A22 | R-L2 |
|---|---|---|
| slip per stance cm (mean L/R) | 2.24 | 2.53 |
| slip per stance cm (p90 L/R) | 3.05 | 3.65 |
| slip speed cm/s (force-weighted mean L/R) | 11.1 | 11.5 |
| foot-origin drift per stance cm (mean L/R) | 2.26 | 2.74 |
| share of loaded substeps > 10 cm/s % (L/R) | 12.8 / 15.3 | 15.3 / 16.1 |
| 50 Hz sole-centre stance speed p50 / p95 cm/s (gait metric W6) | 15.2 / 80.1 | 14.6 / 88.4 |

**Nominal: CoM / CoP on the stance foot in single support (u: 0 = heel, 1 = toe)**

| metric | A22 | R-L2 |
|---|---|---|
| CoM u mean | 0.64 | 0.62 |
| CoM u p90 | 1.02 | 1.02 |
| CoM ahead of the toe % | 11.2 | 13.1 |
| CoM on the front quarter % | 40.8 | 37.7 |
| CoM toe margin cm (mean) | 7.29 | 7.72 |
| CoM toe margin cm (min) | -7.45 | -6.37 |
| CoP u mean | 0.77 | 0.74 |
| CoP on the front quarter % | 63.8 | 59.6 |
| steps whose max CoM u exceeds the toe % | 21.1 | 37.5 |
| reference (kinematic) CoM u / ahead of toe % | 0.86 / 32.7 |  |

**Nominal: per-phase ankle error rad / ankle torque N·m / wy_std**

| phase | A22 | R-L2 |
|---|---|---|
| single support (frames) | 0.0579 / 7.93 / 0.540 | 0.0640 / 7.91 / 0.543 |
| double support (frames) | 0.0574 / 10.50 / 0.374 | 0.0654 / 10.82 / 0.420 |
| flight (frames) | 0.0545 / 5.20 / 0.471 | 0.0518 / 5.02 / 0.507 |
| whole-clip ankle error rad / torque N·m / wy_std | 0.0576 / 8.15 / 0.516 | 0.0636 / 8.35 / 0.520 |

**Pitch zero-offset scan: fell@frame, or joint_err rad (deploy graph, nominal physics otherwise)**

| pitch bias deg | A22 | R-L2 |
|---|---|---|
| -2.0 | FELL@113 | FELL@92 |
| -1.0 | FELL@123 | FELL@85 |
| -0.5 | FELL@123 | FELL@87 |
| -0.25 | FELL@247 | FELL@78 |
| -0.1 | FELL@137 | FELL@78 |
| -0.05 | FELL@137 | FELL@78 |
| -0.02 | FELL@148 | FELL@78 |
| 0.02 | FELL@135 | FELL@78 |
| 0.05 | FELL@172 | FELL@78 |
| 0.1 | FELL@181 | FELL@78 |
| 0.25 | FELL@128 | FELL@78 |
| 0.5 | ok | FELL@77 |
| 1.0 | ok | FELL@86 |
| 2.0 | FELL@172 | FELL@153 |

**Pitch zero-offset scan: forward velocity bias cm/s (completed runs)**

| pitch bias deg | A22 | R-L2 |
|---|---|---|
| -2.0 | FELL@113 | FELL@92 |
| -1.0 | FELL@123 | FELL@85 |
| -0.5 | FELL@123 | FELL@87 |
| -0.25 | FELL@247 | FELL@78 |
| -0.1 | FELL@137 | FELL@78 |
| -0.05 | FELL@137 | FELL@78 |
| -0.02 | FELL@148 | FELL@78 |
| 0.02 | FELL@135 | FELL@78 |
| 0.05 | FELL@172 | FELL@78 |
| 0.1 | FELL@181 | FELL@78 |
| 0.25 | FELL@128 | FELL@78 |
| 0.5 | +29.3 | FELL@77 |
| 1.0 | +0.8 | FELL@86 |
| 2.0 | FELL@172 | FELL@153 |

**Pitch zero-offset scan: pitch_rel deg / com_x_rel cm (completed runs)**

| pitch bias deg | A22 | R-L2 |
|---|---|---|
| -2.0 | FELL@113 | FELL@92 |
| -1.0 | FELL@123 | FELL@85 |
| -0.5 | FELL@123 | FELL@87 |
| -0.25 | FELL@247 | FELL@78 |
| -0.1 | FELL@137 | FELL@78 |
| -0.05 | FELL@137 | FELL@78 |
| -0.02 | FELL@148 | FELL@78 |
| 0.02 | FELL@135 | FELL@78 |
| 0.05 | FELL@172 | FELL@78 |
| 0.1 | FELL@181 | FELL@78 |
| 0.25 | FELL@128 | FELL@78 |
| 0.5 | +5.37 / +5.36 | FELL@77 |
| 1.0 | -0.18 / -2.73 | FELL@86 |
| 2.0 | FELL@172 | FELL@153 |

**Wood-floor friction scan: fell@frame, or joint_err rad**

| friction mu | A22 | R-L2 |
|---|---|---|
| 0.7 | 0.0439 | 0.0465 |
| 0.6 | 0.0441 | 0.0466 |
| 0.5 | 0.0447 | 0.0474 |
| 0.4 | 0.0479 | 0.0495 |
| 0.3 | 0.0563 | 0.0644 |

**Wood-floor friction scan: slip per stance cm (L/R mean) / slip speed cm/s**

| friction mu | A22 | R-L2 |
|---|---|---|
| 0.7 | 2.38 / 12.2 | 2.51 / 12.6 |
| 0.6 | 2.38 / 13.1 | 2.98 / 13.8 |
| 0.5 | 2.85 / 14.7 | 3.27 / 15.6 |
| 0.4 | 3.57 / 21.6 | 3.53 / 20.1 |
| 0.3 | 4.52 / 39.5 | 4.78 / 43.4 |

**Backward whole-body CoM shift (com_lean): status, pitch_rel deg / com_x_rel cm of completed runs**

| CoM cm | A22 | R-L2 |
|---|---|---|
| 0.56 | FELL@247 | FELL@78 |
| 1.5 | FELL@124 | FELL@77 |
| 2.6 | FELL@79 | FELL@80 |
| 3.2 | FELL@86 | FELL@86 |

**Robustness probes: fell@frame (real_proxy = noise + delay + dynamics + CoM; noise = training observation noise only)**

| probe | A22 | R-L2 |
|---|---|---|
| real_proxy seed 0 | FELL@49 | FELL@74 |
| real_proxy seed 1 | FELL@72 | FELL@67 |
| obs noise seed 0 | FELL@130 | FELL@73 |
| obs noise seed 1 | FELL@247 | FELL@80 |
| obs noise seed 2 | FELL@184 | FELL@73 |
| initial joint perturbation 1e-4 rad, seed 0 | ok | ok |
| initial joint perturbation 1e-4 rad, seed 1 | ok | ok |
| initial joint perturbation 1e-3 rad, seed 0 | ok | ok |
| initial joint perturbation 1e-3 rad, seed 1 | ok | ok |

**Previous deploy reference dance1_subject3_255_706 (15 s): status · joint_err / body err mm / SS ankle err**

| test | A22 | R-L2 |
|---|---|---|
| nominal | ok 0.0333 / 8.9 / 0.0376 | ok 0.0343 / 9.7 / 0.0431 |
| pitch bias -1 deg | FELL@623 | ok 0.0606 / 40.3 / 0.0925 |
| pitch bias -0.5 deg | FELL@601 | ok 0.0561 / 37.5 / 0.0831 |
| pitch bias -0.25 deg | ok 0.0592 / 42.6 / 0.0887 | ok 0.0627 / 45.1 / 0.1035 |
| pitch bias +0.25 deg | ok 0.0579 / 41.2 / 0.0786 | ok 0.0557 / 37.5 / 0.0811 |
| pitch bias +0.5 deg | FELL@596 | ok 0.0605 / 42.9 / 0.0929 |
| pitch bias +1 deg | FELL@602 | ok 0.0557 / 39.4 / 0.0868 |
| friction 0.6 | ok 0.0335 / 9.1 / 0.0378 | ok 0.0345 / 9.8 / 0.0430 |
| friction 0.4 | ok 0.0339 / 9.6 / 0.0390 | ok 0.0347 / 9.9 / 0.0429 |
| backward CoM 2.6 cm | FELL@665 | ok 0.0546 / 36.2 / 0.0835 |
| real_proxy seed 0 | FELL@44 | FELL@82 |

**dance1 nominal: end drift norm cm / per-step drift |mean| cm · slip per stance cm / speed cm/s**

| metric | A22 | R-L2 |
|---|---|---|
| dance1 nominal | 3.8 / 0.82 · 2.38 / 1.3 | 0.2 / 0.76 · 2.43 / 1.1 |

**Deploy-graph replay on the kit reference (tools/f1_deploy_check.py) and pre-registered gates A1–A5**

| item | A22 | R-L2 |
|---|---|---|
| deploy check: frames / joint_err rad / body err mm | 249/249 / 0.0444 / 14.3 | 249/249 / 0.0466 / 15.1 |
| A1–A5 (4 clips) | PASS | PASS |
| dance1_subject3_255_706 | ✓ A2 8.9 A3 0.0333 A4 98.3/94.5 A5 0.00 | ✓ A2 9.7 A3 0.0343 A4 96.4/93.5 A5 0.00 |
| dance2_subject1_352_795 | ✓ A2 8.6 A3 0.0340 A4 97.9/98.2 A5 1.36 | ✓ A2 9.0 A3 0.0359 A4 98.6/98.2 A5 0.14 |
| dance2_subject4_2835_2925 | ✓ A2 8.0 A3 0.0338 A4 100.0/100.0 A5 0.00 | ✓ A2 9.1 A3 0.0368 A4 100.0/100.0 A5 0.00 |
| dance2_subject3_300_450 | ✓ A2 39.0 A3 0.0515 A4 96.4/100.0 A5 0.00 | ✓ A2 30.3 A3 0.0552 A4 96.0/94.4 A5 0.00 |
