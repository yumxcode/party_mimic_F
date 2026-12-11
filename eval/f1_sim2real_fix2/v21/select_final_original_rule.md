| policy | A1-A5 | joint_err | SS ankle | slip cm (nominal / mu 0.4) | end drift cm | vel bias fwd cm/s | lean gain deg/deg | pitch vbias slope cm/s/deg | eligible |
|---|---|---|---|---|---|---|---|---|---|
| f1_dance_drlite_a50_s0_ucloud | PASS | 0.0483 | 0.0612 | 2.05 / 2.93 | 7.7 | +0.03 | -1.05 | 1.61 | yes |
| f1_dance_drlite_k1_a50_s0_ucloud | PASS | 0.0477 | 0.0622 | 2.13 / 2.68 | 13.1 | +1.52 | -1.03 | 1.78 | yes |
| f1_dance_drlite_t1ft_a50_s0_ucloud | PASS | 0.0511 | 0.0683 | 2.06 / 3.07 | 12.5 | +1.18 | -0.76 | 0.46 | no: joint_err 0.0511 > 0.0492; SS ankle 0.0683 > 0.0626 |
| f1_dance_drlite_k1_t1ft_a50_s0_ucloud | PASS | 0.0497 | 0.0576 | 1.95 / 3.01 | 5.3 | -0.82 | -0.78 | 0.50 | no: joint_err 0.0497 > 0.0492 |
SELECT f1_dance_drlite_k1_a50_s0_ucloud
