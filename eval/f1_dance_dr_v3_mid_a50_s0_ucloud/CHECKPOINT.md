# Checkpoint — f1_dance_dr_v3_mid_a50_s0_ucloud (torso payload, mid dose)

dr_v3_mid = dr_v1 + torso payload <=2.6 kg at local x ∈ [−0.21, +0.21] m on `lumbar_pitch_link`
(whole-body CoM ≈ ±1.6 cm), ankle action_scale x0.5, 12k it / 4096 envs / seed 0, ucloud. Dose control for
the dr_v3 full-dose run. `DR_SUMMARY` printed in the train log:
`{'profile': 'dr_v3_mid', ..., 'ankle_scale_mult': 0.5, 'torso_payload_kg': 2.6,
'torso_payload_pos_m': (-0.21, 0.21), 'whole_body_com_x_cm': 1.6}`

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v3_mid_a50_s0_ucloud/last.pt` |
| 大小 | 135,309,057 B (129 MiB) |
| md5 | `6fd620163e985f447749a8e138beda82` |
| 12k 指标 | sim_r 0.7938, term_frac 0.0, ep_len 105.0 (`train_log.csv`) |
| nominal 选定舞蹈 | joint_err 0.0486（dr_v1 x0.5 0.0445，+9.2 %）；单撑踝误差 0.0666（0.0582，+14.4 %）；踝力矩 8.13；双撑 wy_std 0.381 |
| nominal dance1 | joint_err 0.0330（旧 0.0334）；单撑踝误差 0.0369（旧 0.0395，−6.6 %）；踝力矩 6.67（7.07，−5.7 %）；双撑 wy_std 0.296 |
| 全身 CoM 扫描 0.56/1.5/2.6/3.2 cm | 选定舞蹈 102/156/75/79 帧跌倒；dance1 0.56/1.5/2.6 cm 完成 750，3.2 cm 跌倒 615 |

结论：中等剂量与全剂量在 dance1 上表现接近（都覆盖到 2.6 cm、3.2 cm 失败），但选定舞蹈都失败；
剂量不是选定舞蹈的决定因素。评估 JSON `eval/f1_sim2real/v3_sweep_mid_*.json`、`v3_mid_*`。
