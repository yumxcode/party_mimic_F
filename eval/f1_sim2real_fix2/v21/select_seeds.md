| policy | A1-A5 | joint_err | SS ankle | slip cm (nominal / mu 0.4) | end drift cm | vel bias fwd cm/s | lean gain deg/deg | pitch vbias slope cm/s/deg | eligible |
|---|---|---|---|---|---|---|---|---|---|
| f1_dance_dr_v1_a50_s1_ucloud | PASS | 0.0500 | 0.0670 | 2.21 / 3.14 | 3.3 | -0.27 | -1.05 | 0.92 | no: joint_err 0.0500 > 0.0492; SS ankle 0.0670 > 0.0626 |
| f1_dance_drlite_a50_s0_ucloud | PASS | 0.0483 | 0.0612 | 2.05 / 2.93 | 7.7 | +0.03 | -1.05 | 1.61 | yes |
| f1_dance_drlite_a50_s1_ucloud | FAIL | 0.0454 | 0.0590 | 2.18 / 3.13 | 12.3 | +1.89 | -1.05 | 1.21 | no: A1-A5 FAIL; forward velocity bias +1.89 vs base +0.92 cm/s; end drift 12.3 vs base 9.1 cm |
| f1_dance_drlite_k1_t1ft_a50_s0_ucloud | PASS | 0.0497 | 0.0576 | 1.95 / 3.01 | 5.3 | -0.82 | -0.78 | 0.50 | no: joint_err 0.0497 > 0.0492 |
| f1_dance_drlite_k1_t1ft_a50_s1_ucloud | FAIL | 0.0610 | 0.0858 | 2.01 / 3.89 | 76.2 | +9.35 | -0.77 | 1.13 | no: A1-A5 FAIL; joint_err 0.0610 > 0.0492; SS ankle 0.0858 > 0.0626; slip@0.4 3.89 > 3.58; forward velocity bias +9.35 vs base +0.92 cm/s; end drift 76.2 vs base 9.1 cm |
BEST f1_dance_drlite_a50_s0_ucloud
