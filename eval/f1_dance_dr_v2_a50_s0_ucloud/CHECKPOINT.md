# Checkpoint — f1_dance_dr_v2_a50_s0_ucloud (falsified whole-body CoM attempt)

**阴性结果，不进入交付包。** dr_v2 = dr_v1 + `com_range` x ±0.17 m on lumbar_pitch_link（18.8 % 质量
⇒ 全身 CoM ±3.2 cm），踝 action_scale x0.5，12k it / 4096 envs / seed 0，ucloud。

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v2_a50_s0_ucloud/last.pt` |
| 大小 | 135,278,337 B (129 MiB) |
| md5 | `91dcf9e68457a20cfa14dce4042d2d95` |
| 12k 指标 | sim_r 0.8004, term_frac 0.00039, ep_len 98.5 (`train_log.csv`) |
| nominal 选定舞蹈 | joint_err 0.0521（dr_v1 x0.5 0.0445，+17 %）；单撑踝误差 0.0616（0.0582，+5.8 %）；踝力矩 8.06 |
| 全身 CoM 扫描 0.56/1.5/2.6/3.2 cm | 选定舞蹈 79/80/84/80 帧跌倒；部署参考 50/42/40/39 帧跌倒（全部失败） |

结论：把 lumbar_pitch_link 的 CoM 局部拉到 ±17 cm 不是可行的 payload 等效；nominal 跟踪退化，用户量级
仍未覆盖。下一步需要真正的躯干 payload（质量×位置）项，或先确认用户 CoM_x 定义。评估 JSON
`eval/f1_sim2real/v2_*.json`；训练脚本 `scripts/f1_ucloud_sim2real_train_v2.sh`。
