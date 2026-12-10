# Checkpoint — f1_dance_dr_v3_a50_s0_ucloud (torso payload, full dose)

dr_v3 = dr_v1 + **torso payload mass × fore-aft position**: <=6.0 kg at local x ∈ [−0.21, +0.21] m on
`lumbar_pitch_link` (6.057 kg / 32.22 kg), whole-body CoM ≈ ±3.3 cm; ankle action_scale x0.5; 12k it /
4096 envs / seed 0; ucloud. `DR_SUMMARY` printed in the train log:
`{'profile': 'dr_v3', 'com_range': ((-0.04, 0.04), (-0.05, 0.05), (-0.05, 0.05)), 'ankle_scale_mult': 0.5,
'torso_payload_kg': 6.0, 'torso_payload_pos_m': (-0.21, 0.21), 'whole_body_com_x_cm': 3.3}`

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v3_a50_s0_ucloud/last.pt` |
| 大小 | 135,309,057 B (129 MiB) |
| md5 | `186c8ea9c2a7b047bc5c62452322c547` |
| 12k 指标 | sim_r 0.8062, term_frac 0.0, ep_len 105.1 (`train_log.csv`) |
| nominal 选定舞蹈 | joint_err 0.0469（dr_v1 x0.5 0.0445，+5.4 %）；单撑踝误差 0.0606（0.0582，+4.1 %）；踝力矩 7.72（8.06，−4.2 %）；双撑 wy_std 0.417（0.374，+11.5 %） |
| nominal dance1（部署参考） | joint_err 0.0329（旧 0.0334）；单撑踝误差 0.0357（旧 0.0395，−9.6 %）；踝力矩 6.76（7.07，−4.4 %）；双撑 wy_std 0.288（0.298） |
| 全身 CoM 扫描 0.56/1.5/2.6/3.2 cm | 选定舞蹈 98/84/86/138 帧跌倒；dance1 0.56/1.5/2.6 cm 完成 750，3.2 cm 跌倒 635 |

结论：payload 项**没有牺牲**部署参考上的单撑跟踪（单撑踝误差 −9.6 %、力矩 −4.4 %），并把 dance1 的
可覆盖全身 CoM 提到 2.6 cm（dr_v1 x0.5 在 0.56/1.5 cm 跌倒）；但选定舞蹈在 0.56–3.2 cm 全部跌倒，
3.2 cm 仍未覆盖。因此不替换主交付（主交付仍为 dr_v1 x0.5），作为部署参考候选保留。评估 JSON
`eval/f1_sim2real/v3_*.json`；训练脚本 `scripts/f1_ucloud_sim2real_train_v3.sh`。
