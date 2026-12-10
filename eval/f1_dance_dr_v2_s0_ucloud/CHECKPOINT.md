# Checkpoint — f1_dance_dr_v2_s0_ucloud (falsified whole-body CoM control)

**阴性结果，不进入交付包。** dr_v2 = dr_v1 + `com_range` x ±0.17 m on lumbar_pitch_link（18.8 % 质量
⇒ 全身 CoM ±3.2 cm），踝 action_scale x1.0（对照），12k it / 4096 envs / seed 0，ucloud。

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v2_s0_ucloud/last.pt` |
| 大小 | 135,278,337 B (129 MiB) |
| md5 | `7b820104c96254a13dcb5d0c47ba57d8` |
| 12k 指标 | sim_r 0.8210, term_frac 0.00039, ep_len 103.4 (`train_log.csv`) |
| nominal 选定舞蹈 | joint_err 0.0488（dr_v1 x1.0 0.0456，+7 %）；单撑踝误差 0.0612（0.0578，+6 %）；踝力矩 8.84 |
| 全身 CoM 扫描 0.56/1.5/2.6/3.2 cm | 选定舞蹈 94/76/116/80 帧跌倒；部署参考 0.56/1.5/2.6 cm 完成 750，3.2 cm 跌倒 592 |

结论：与 x0.5 一样，加宽连杆 CoM 不能覆盖用户量级且退化 nominal；不进入交付包。评估 JSON
`eval/f1_sim2real/v2_*.json`；训练脚本 `scripts/f1_ucloud_sim2real_train_v2.sh`。
