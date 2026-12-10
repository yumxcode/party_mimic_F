# Sim2real 策略模型

**2026-12-10 sim2real DR 线（新）**：`deliver/deploy_kit/f1_dance_dr_v1_a50_s0_ucloud/`（交付：dr_v1 + 踝 action_scale x0.5，选定舞蹈
`dance2_subject4_6300_6450`）与 `deliver/deploy_kit/f1_dance_dr_v1_s0_ucloud/`（对照：dr_v1 + 踝 x1.0）；
`deliver/deploy_kit/f1_dance_dr_v3_a50_s0_ucloud/`（候选：dr_v1 + 躯干 payload ≤6 kg/±0.21 m，dance1 覆盖到
2.6 cm；不替换主交付）。部署接口与下面的
三个历史策略完全一致（外部参考 deploy 图：`proprio [930]` / `root_quat_hist [80]` / `ref_joint_pos [348]` /
`ref_root [84]` → `action [29]`）。报告与对比见 `docs/sim2sim_report.md` §12。

本地对比视频 `videos/f1_all_e6b_compare_*.mp4`、`videos/f1_all_compare_*.mp4`、`videos/f1_dance_v6b_compare.mp4` 所用的三个策略的 checkpoint（PartyMimic / mjlab 训练栈 `.pt`，2026-12-02 导出）：

| 目录 | 模型文件 | gradmotion | 判定 checkpoint | 训练库（单一策略覆盖整库） | CPU MuJoCo 预注册门 | 对比视频 |
|---|---|---|---|---|---|---|
| `f1_all_e6b_s0/` | `f1_all_e6b_s0_ckpt_008000.pt`（36.5 MB） | TASK_20261130_339（账号 82） | ckpt 8000（训练侧选中） | 走 v7 70 + 跑 e1g 39 + 舞 v6 49 = 158 段（`data/motions/f1_all_e6b`） | 舞蹈 A1–A5 **4/4**；行走 2/6；跑步 0/6 | `videos/f1_all_e6b_compare_{walk,run,dance}.mp4` |
| `f1_all_s0/` | `f1_all_s0_ckpt_008000.pt`（36.5 MB） | TASK_20261130_129（账号 82） | ckpt 8000（训练侧选中） | 走 v7 70 + 跑 v7 33 + 舞 v6 49 = 152 段（`data/motions/f1_all`） | 舞蹈 **4/4**；行走 2/6；跑步 0/6 | `videos/f1_all_compare_{walk,run,dance}.mp4` |
| `f1_dance_v6b_s0/` | `f1_dance_v6b_s0_last.pt.part-00…03`（合并后 132,479,937 B，md5 `eb678684…`） | TASK_20261128_111（账号 85） | last.pt（12k it） | 舞蹈 v6 49 段（`data/motions/f1`） | 舞蹈 A1–A5 **4/4** | `videos/f1_dance_v6b_compare.mp4` |

`f1_all_e6b_s0` 与 `f1_all_s0` 都是**走、跑、舞合一的单策略**（视频里每段一个 ONNX 只是同一策略内嵌各自参考动作的导出件）；两者差别只在跑库（e6b 用弹道桥接修复了飞行段根高），行走与舞蹈表现相当。三者都在上游 PartyMimic `8ee9894` 上训练：12k it / 4096 envs / seed 0，`--v_guard 5`。

## 使用

* 合并舞蹈 checkpoint：`cat f1_dance_v6b_s0_last.pt.part-00 f1_dance_v6b_s0_last.pt.part-01 f1_dance_v6b_s0_last.pt.part-02 f1_dance_v6b_s0_last.pt.part-03 > f1_dance_v6b_s0_last.pt`（GitHub API 单次上传上限，故按 34 MB 切片；校验 md5 `eb678684…`）。
* 由 checkpoint 导出任意片段的 ONNX：`scripts/f1_ckpt_export.py`（训练栈 `uv run`）；导出的 ONNX 内嵌部署参数——`joint_stiffness`（kp）、`joint_damping`（kd）、`default_joint_pos`（q0）、`action_scale`、`body_names`、`observation_history = 10`、`control_dt = 0.02`、`observation_names = joint_pos, joint_vel, base_ang_vel, projected_gravity, actions, motion_anchor_ori_b`（99 维/帧），目标关节角 = `q0 + action_scale * action`。观测构造与逐帧对齐规则见 `tools/f1_sim2sim.py` 文件头。
* 验收与交叉核对：`eval/f1_all_e6b_s0/ckpt8k/acceptance_*/`、`eval/f1_all_s0/ckpt8k/acceptance_*/`、`eval/f1_dance_v6b_s0/acceptance/`（本机），报告 `docs/sim2sim_report.md` §11、`docs/sim2sim_report_walk_run.md` §5/§9.9。

**真机使用范围（如实，首轮修订 v1 口径）**：舞蹈片段最可靠（4/4）；行走 2/6 = B3 直线与 B5 倒退全门通过；LAFAN_walk 与 B10 转向 45° 滑移很小（3–4 cm）但滚动比不过 v1 的 W4（v5 下通过）；留出慢走滑移 30–42 cm、留出 90° 转向滑移 15–17 cm 未过门；跑步片段没有腾空相（R9 0/6），不建议作为跑步验证对象。
