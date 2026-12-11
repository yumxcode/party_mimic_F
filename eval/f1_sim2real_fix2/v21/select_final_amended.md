| policy | A1-A5 | joint_err | SS ankle | slip cm (nominal / mu 0.4) | end drift cm | vel bias fwd cm/s | lean gain deg/deg | pitch vbias slope cm/s/deg | eligible |
|---|---|---|---|---|---|---|---|---|---|
| f1_dance_drlite_a50_s0_ucloud | PASS | 0.0483 | 0.0612 | 2.05 / 2.93 | 7.7 | +0.03 | -1.05 | 1.61 | yes |
| f1_dance_drlite_k1_a50_s0_ucloud | PASS | 0.0477 | 0.0622 | 2.13 / 2.68 | 13.1 | +1.52 | -1.03 | 1.78 | no: forward velocity bias +1.52 vs base +0.92 cm/s; end drift 13.1 vs base 9.1 cm |
| f1_dance_drlite_t1ft_a50_s0_ucloud | PASS | 0.0511 | 0.0683 | 2.06 / 3.07 | 12.5 | +1.18 | -0.76 | 0.46 | no: joint_err 0.0511 > 0.0492; SS ankle 0.0683 > 0.0626; forward velocity bias +1.18 vs base +0.92 cm/s; end drift 12.5 vs base 9.1 cm |
| f1_dance_drlite_k1_t1ft_a50_s0_ucloud | PASS | 0.0497 | 0.0576 | 1.95 / 3.01 | 5.3 | -0.82 | -0.78 | 0.50 | no: joint_err 0.0497 > 0.0492 |
| f1_dance_dr_v1_rL2_a50_s0_ucloud | PASS | 0.0467 | 0.0636 | 2.32 / 3.21 | 4.0 | -0.06 | -1.06 | 1.00 | no: SS ankle 0.0636 > 0.0626 |
| f1_dance_dr_v1_r2a_a50_s0_ucloud | FAIL | 0.0611 | 0.0877 | 2.24 / 2.82 | 11.1 | -3.17 | -1.27 | 3.80 | no: A1-A5 FAIL; joint_err 0.0611 > 0.0492; SS ankle 0.0877 > 0.0626; forward velocity bias -3.17 vs base +0.92 cm/s; end drift 11.1 vs base 9.1 cm |
| f1_dance_dr_v1_tilt_a50_s0_ucloud | FAIL | 0.0446 | 0.0591 | 2.16 / 3.33 | 9.5 | +0.45 | -0.09 | 0.48 | no: A1-A5 FAIL |
| f1_dance_dr_v1_t1_a50_s0_ucloud_tilt | FAIL | 0.0486 | 0.0646 | 2.32 / 3.24 | 5.8 | +0.08 | -0.76 | 0.68 | no: A1-A5 FAIL; SS ankle 0.0646 > 0.0626 |
SELECT f1_dance_drlite_a50_s0_ucloud
