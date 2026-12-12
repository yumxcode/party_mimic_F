Seeds per configuration (selected dance, CPU MuJoCo deploy graph, tool v2.1); baseline = old config (dr_v1). Median (range = max - min); failed seeds are kept.

| configuration | seeds | A1-A5 pass | held-out foot-flatness L/R per seed | joint_err rad | local body err mm | single-support ankle err rad | end drift cm | forward velocity bias cm/s | slip cm/stance, nominal | slip cm/stance, mu 0.4 | slip speed cm/s, nominal | lean gain deg/deg | pitch-offset drift slope cm/s/deg | dance1 end drift cm | dance1 slip cm/stance |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old config (dr_v1) | 3 | 2/3 | 96.4/100.0; 96.8/97.6; 96.4/77.1 | 0.0487 (0.0058) | 16.5 (2.5) | 0.0670 (0.0108) | 9.06 (9.33) | 0.07 (1.19) | 2.17 (0.12) | 3.25 (0.20) | 10.1 (1.4) | -1.03 (0.05) | 1.14 (0.52) | 1.45 (2.22) | 2.07 (0.29) |
| D (dr_v1_lite) | 3 | 1/3 | 97.2/92.8; 94.8/57.8; 69.1/76.3 | 0.0464 (0.0029) | 15.3 (1.4) | 0.0612 (0.0062) | 7.69 (8.27) | 0.03 (3.20) | 2.18 (0.30) | 3.13 (0.70) | 10.0 (0.9) | -1.05 (0.03) | 1.61 (0.85) | 2.59 (2.25) | 2.06 (0.40) |
| F3 (D + kernel k1) | 3 | 2/3 | 97.2/99.2; 95.6/100.0; 66.4/69.5 | 0.0491 (0.0027) | 16.3 (1.0) | 0.0625 (0.0026) | 7.01 (6.92) | -0.23 (3.20) | 2.13 (0.05) | 3.05 (0.46) | 10.8 (1.4) | -1.03 (0.09) | 1.50 (0.38) | 2.42 (1.66) | 1.87 (0.32) |
| FT2 fine-tune from F3 s0 | 3 | 2/3 | 97.6/100.0; 98.4/81.5; 97.6/91.2 | 0.0536 (0.0113) | 17.9 (5.2) | 0.0706 (0.0282) | 6.96 (70.92) | -0.82 (11.28) | 2.01 (0.28) | 3.38 (0.88) | 10.8 (6.5) | -0.78 (0.01) | 0.59 (0.63) | 2.59 (3.44) | 2.05 (0.56) |
| FT2 fine-tune from F3 s1/s2 | 2 | 1/2 | 96.8/100.0; 76.7/77.5 | 0.0487 (0.0052) | 16.1 (3.2) | 0.0632 (0.0070) | 8.48 (0.03) | 0.56 (0.31) | 2.17 (0.17) | 2.97 (0.14) | 10.9 (0.0) | -0.72 (0.21) | 0.29 (0.34) | 5.48 (4.35) | 1.81 (0.41) |
| FT (D + tilt fine-tune) | 1 | 1/1 | 96.4/100.0 | 0.0511 (0.0000) | 16.6 (0.0) | 0.0683 (0.0000) | 12.52 (0.00) | 1.18 (0.00) | 2.06 (0.00) | 3.07 (0.00) | 10.1 (0.0) | -0.76 (0.00) | 0.46 (0.00) | 5.74 (0.00) | 2.11 (0.00) |

Difference test vs old config (dr_v1) (pre-registered): a configuration differs on a metric only if |median difference| > the larger of the two seed ranges.

| configuration | metric | baseline median (range) | config median (range) | median difference | larger range | verdict |
|---|---|---|---|---|---|---|
| D (dr_v1_lite) | joint_err rad | 0.0487 (0.0058) | 0.0464 (0.0029) | -0.0023 | 0.0058 | no distinguishable difference |
| D (dr_v1_lite) | local body err mm | 16.5 (2.5) | 15.3 (1.4) | -1.3 | 2.5 | no distinguishable difference |
| D (dr_v1_lite) | single-support ankle err rad | 0.0670 (0.0108) | 0.0612 (0.0062) | -0.0058 | 0.0108 | no distinguishable difference |
| D (dr_v1_lite) | end drift cm | 9.06 (9.33) | 7.69 (8.27) | -1.37 | 9.33 | no distinguishable difference |
| D (dr_v1_lite) | forward velocity bias cm/s | 0.07 (1.19) | 0.03 (3.20) | -0.05 | 3.20 | no distinguishable difference |
| D (dr_v1_lite) | slip cm/stance, nominal | 2.17 (0.12) | 2.18 (0.30) | +0.01 | 0.30 | no distinguishable difference |
| D (dr_v1_lite) | slip cm/stance, mu 0.4 | 3.25 (0.20) | 3.13 (0.70) | -0.13 | 0.70 | no distinguishable difference |
| D (dr_v1_lite) | slip speed cm/s, nominal | 10.1 (1.4) | 10.0 (0.9) | -0.1 | 1.4 | no distinguishable difference |
| D (dr_v1_lite) | lean gain deg/deg | -1.03 (0.05) | -1.05 (0.03) | -0.02 | 0.05 | no distinguishable difference |
| D (dr_v1_lite) | pitch-offset drift slope cm/s/deg | 1.14 (0.52) | 1.61 (0.85) | +0.47 | 0.85 | no distinguishable difference |
| D (dr_v1_lite) | dance1 end drift cm | 1.45 (2.22) | 2.59 (2.25) | +1.14 | 2.25 | no distinguishable difference |
| D (dr_v1_lite) | dance1 slip cm/stance | 2.07 (0.29) | 2.06 (0.40) | -0.01 | 0.40 | no distinguishable difference |
| F3 (D + kernel k1) | joint_err rad | 0.0487 (0.0058) | 0.0491 (0.0027) | +0.0004 | 0.0058 | no distinguishable difference |
| F3 (D + kernel k1) | local body err mm | 16.5 (2.5) | 16.3 (1.0) | -0.3 | 2.5 | no distinguishable difference |
| F3 (D + kernel k1) | single-support ankle err rad | 0.0670 (0.0108) | 0.0625 (0.0026) | -0.0045 | 0.0108 | no distinguishable difference |
| F3 (D + kernel k1) | end drift cm | 9.06 (9.33) | 7.01 (6.92) | -2.05 | 9.33 | no distinguishable difference |
| F3 (D + kernel k1) | forward velocity bias cm/s | 0.07 (1.19) | -0.23 (3.20) | -0.31 | 3.20 | no distinguishable difference |
| F3 (D + kernel k1) | slip cm/stance, nominal | 2.17 (0.12) | 2.13 (0.05) | -0.04 | 0.12 | no distinguishable difference |
| F3 (D + kernel k1) | slip cm/stance, mu 0.4 | 3.25 (0.20) | 3.05 (0.46) | -0.20 | 0.46 | no distinguishable difference |
| F3 (D + kernel k1) | slip speed cm/s, nominal | 10.1 (1.4) | 10.8 (1.4) | +0.7 | 1.4 | no distinguishable difference |
| F3 (D + kernel k1) | lean gain deg/deg | -1.03 (0.05) | -1.03 (0.09) | -0.01 | 0.09 | no distinguishable difference |
| F3 (D + kernel k1) | pitch-offset drift slope cm/s/deg | 1.14 (0.52) | 1.50 (0.38) | +0.36 | 0.52 | no distinguishable difference |
| F3 (D + kernel k1) | dance1 end drift cm | 1.45 (2.22) | 2.42 (1.66) | +0.97 | 2.22 | no distinguishable difference |
| F3 (D + kernel k1) | dance1 slip cm/stance | 2.07 (0.29) | 1.87 (0.32) | -0.20 | 0.32 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | joint_err rad | 0.0487 (0.0058) | 0.0536 (0.0113) | +0.0049 | 0.0113 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | local body err mm | 16.5 (2.5) | 17.9 (5.2) | +1.4 | 5.2 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | single-support ankle err rad | 0.0670 (0.0108) | 0.0706 (0.0282) | +0.0036 | 0.0282 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | end drift cm | 9.06 (9.33) | 6.96 (70.92) | -2.10 | 70.92 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | forward velocity bias cm/s | 0.07 (1.19) | -0.82 (11.28) | -0.89 | 11.28 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | slip cm/stance, nominal | 2.17 (0.12) | 2.01 (0.28) | -0.16 | 0.28 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | slip cm/stance, mu 0.4 | 3.25 (0.20) | 3.38 (0.88) | +0.13 | 0.88 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | slip speed cm/s, nominal | 10.1 (1.4) | 10.8 (6.5) | +0.7 | 6.5 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | lean gain deg/deg | -1.03 (0.05) | -0.78 (0.01) | +0.25 | 0.05 | DIFFERENT |
| FT2 fine-tune from F3 s0 | pitch-offset drift slope cm/s/deg | 1.14 (0.52) | 0.59 (0.63) | -0.55 | 0.63 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | dance1 end drift cm | 1.45 (2.22) | 2.59 (3.44) | +1.14 | 3.44 | no distinguishable difference |
| FT2 fine-tune from F3 s0 | dance1 slip cm/stance | 2.07 (0.29) | 2.05 (0.56) | -0.02 | 0.56 | no distinguishable difference |
| FT2 fine-tune from F3 s1/s2 | (only 2 seed(s): listed above, not tested) | | | | | not tested |
| FT (D + tilt fine-tune) | (only 1 seed(s): listed above, not tested) | | | | | not tested |

- FT2 fine-tune from F3 s0: 1 of 12 metrics differ from old config (dr_v1) beyond the seed ranges.
