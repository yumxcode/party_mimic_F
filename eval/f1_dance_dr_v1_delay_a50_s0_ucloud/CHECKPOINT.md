# Checkpoint — f1_dance_dr_v1_delay_a50_s0_ucloud (observation-delay DR)

dr_v1_delay = dr_v1 + **0/1-policy-step observation delay** per sensor group, held with probability 0.5
(`SensingCfg.delay_hold_prob=0.5`), ankle action_scale x0.5, 12k it / 4096 envs / seed 0, ucloud; trained
with `PM_F1_EAGER_COLLECT=1` (stateful sensing chain; no collection CUDA graph, ~1 it/s, 3.35 h).
`DR_SUMMARY` printed in the train log:
`{'profile': 'dr_v1_delay', 'com_range': ((-0.04, 0.04), (-0.05, 0.05), (-0.05, 0.05)),
'ankle_scale_mult': 0.5, 'delay_hold_prob': 0.5, 'obs_delay_steps': '0/1'}`

| 项 | 值 |
|---|---|
| 文件 | `eval/f1_dance_dr_v1_delay_a50_s0_ucloud/last.pt` |
| 大小 | 135,278,337 B (129 MiB) |
| md5 | `d9d048ed95803c986285e20c04fc4182` |
| 12k 指标 | sim_r 0.7910, term_frac 0.00023, ep_len 116.1 (`train_log.csv`) |
| nominal 选定舞蹈 | joint_err 0.0460（dr_v1 x0.5 0.0445，+3.4 %）；单撑踝误差 0.0629（0.0582，+8.1 %）；踝力矩 8.32；双撑 wy_std 0.379 |
| nominal dance1 | joint_err 0.0328（旧 0.0334）；单撑踝误差 0.0377（旧 0.0395，−4.6 %）；踝力矩 6.66（7.07，−5.8 %）；双撑 wy_std 0.290 |
| real_proxy obs_delay=1（seed 0/1） | 跌倒 53/93 帧（dr_v1 x0.5 62/76）；d=0 跌倒 67/64（dr_v1 x0.5 137/72） |

结论：延迟训练**没有牺牲**部署参考上的单撑跟踪（−4.6 %），但 real_proxy 的 obs_delay=1 结果与
未训练延迟的 dr_v1 x0.5 混合（seed 0 更差 53 vs 62，seed 1 更好 93 vs 76），两者都跌倒；说明
real_proxy 的跌倒不只由观测延迟造成，其余扰动组合仍是限制因素。该策略不进入交付包。
评估 JSON `eval/f1_sim2real/v3_real_proxy_delay_*.json`。
