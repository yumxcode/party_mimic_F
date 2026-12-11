# sim2real fix #2 训练产物（ucloud，2026-12-11）

每个臂一个目录：`train_log.csv`（每 50 it 一行）、`args.json`（训练参数）、`eval.log`（训练完自动起的 CPU 评估日志）。
主包与第二候选另含 `last.pt`（135 MB，含优化器状态）。周期 checkpoint（`ckpt_002000.pt` … `ckpt_012000.pt`）与
其余臂的 `last.pt` 只在 ucloud：`/root/ucloud-tmp/fix2/train/<TAG>/`。

所有从零训练的臂：12k it / 4096 envs / 49 段 v6 舞蹈库 / 上游 PartyMimic `8ee9894` / 踝 action_scale ×0.5 / seed 0，
训练脚本 `scripts/f1_ucloud_sim2real_train_fix2.sh`；微调臂 `scripts/f1_ucloud_fix2_finetune.sh`（`--init`，3000 it）。
训练侧补丁（奖励项、倾斜 DR 进观测）由脚本每次运行前自动打到 `/workspace/PartyMimic`（`tools/patch_partymimic_fix2.py`）。

| 目录（TAG） | 臂 | 相对旧包 `f1_dance_dr_v1_a50_s0_ucloud` 的改动 | 结果（CPU MuJoCo 部署图回放 v2.1，选定舞蹈） |
|---|---|---|---|
| `f1_dance_drlite_a50_s0_ucloud/` | **D（主包）** | 只把偏心 DR 收小（`dr_v1_lite`） | A1–A5 PASS；seed 0 上前向速度偏差 +0.92 → +0.03 cm/s、末端位移 9.1 → 7.7 cm（同配置 seed 1 未复现，见下）；joint_err +9 %、单撑踝 +7.5 % |
| `f1_dance_drlite_k1_a50_s0_ucloud/` | F3 | D + 根 xy 位置核 0.25 @ σ 0.05 m | A1–A5 PASS；位移反而变大（13.1 cm）；μ=0.4 滑移最低（2.68 cm）；FT2 的起点 |
| `f1_dance_drlite_k1_t1ft_a50_s0_ucloud/` | **FT2（第二候选）** | F3 的权重 + IMU 倾斜 DR ±1° 进观测再训 3000 it | A1–A5 PASS；零偏漂移斜率 0.50 cm/s/°（可复现）；位移 5.3 cm、滑移 1.95 cm（单种子）；joint_err +12 %（超内部守卫 0.0005 rad） |
| `f1_dance_drlite_t1ft_a50_s0_ucloud/` | FT | D 的权重 + 倾斜 DR ±1° 再训 3000 it | A1–A5 PASS；但跟踪守卫超（joint_err 0.0511、单撑踝 0.0683）、位移 12.5 cm |
| `f1_dance_dr_v1_rL2_a50_s0_ucloud/` | R-L2 | 奖励：根 xy 核 0.5 @ σ 0.05 + 滑移惩罚 −2（dr_v1 不变） | A1–A5 PASS；位移 −56 %，滑移 +7 %，单撑踝 +11.8 %（超守卫） |
| `f1_dance_dr_v1_r2a_a50_s0_ucloud/` | r2a | 奖励：根 xy 核 0.25 @ σ 0.15 + 根水平速度误差 −2 + 归一化滑移 −0.25 | A1–A5 FAIL；joint_err +38 %、单撑踝 +54 % |
| `f1_dance_dr_v1_tilt_a50_s0_ucloud/` | T0 | 倾斜 DR ±2° 进观测（`PM_F1_TILT_IN_OBS=1`） | 前倾增益 −1.0 → −0.10 °/°；held-out A4 77.5 / 49.8 → A1–A5 FAIL |
| `f1_dance_dr_v1_t1_a50_s0_ucloud_tilt/` | T1 | 倾斜 DR ±1° 进观测 | held-out A4 89.6 / 100 → FAIL；单撑踝 +13.5 % |
| `f1_dance_drlite_a50_s1_ucloud/` | D 种子 1 | 同 D，seed 1 | **未复现 D 的收益**：速度偏差 +1.89 cm/s、末端位移 12.3 cm、held-out A4 94.8 / 57.8 → A1–A5 FAIL；joint_err 0.0454 |
| `f1_dance_dr_v1_a50_s1_ucloud/` | 对照种子 1 | 同旧包配置（dr_v1 + 踝 ×0.5），seed 1 | A1–A5 PASS；但 joint_err 0.0500、单撑踝 0.0670 超出本轮跟踪守卫；末端位移 3.3 cm |
| `f1_dance_drlite_k1_t1ft_a50_s1_ucloud/` | FT2 微调种子 1 | 同 FT2，微调 seed 1（同一个 F3 checkpoint） | **坏策略**：回放漂 76 cm、joint_err 0.0610、held-out A4 98.4 / 81.5 → A1–A5 FAIL |

旧包本身的训练日志与 checkpoint 不在这里（`eval/f1_dance_dr_v1_a50_s0_ucloud/`，A22）。r2b、L1、L3 没有训练
（见 `docs/sim2sim_report_fix2.md` §3 / §7）。完整对比、选型规则和每项指标的出处：`docs/sim2sim_report_fix2.md`，
原始评估 JSON：`eval/f1_sim2real_fix2/v21/`（CPU）与 `eval/f1_sim2real_fix2/native/`（训练栈）。
