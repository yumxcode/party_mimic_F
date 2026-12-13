# sim2real fix #2 训练产物（ucloud，2026-12-11 / 12-12）

每个臂一个目录：`train_log.csv`（每 50 it 一行）、`args.json`（训练参数）、`eval.log`（训练完自动起的 CPU 评估日志）；SC1 / TD2 另有 `hook.log`（训练侧奖励项剂量）。
回退包与试验包另含 `last.pt`（135 MB，含优化器状态）。周期 checkpoint（`ckpt_002000.pt` … `ckpt_012000.pt`）与
其余臂的 `last.pt` 只在 ucloud：`/root/ucloud-tmp/fix2/train/<TAG>/`。

所有从零训练的臂：12k it / 4096 envs / 49 段 v6 舞蹈库 / 上游 PartyMimic `8ee9894` / 踝 action_scale ×0.5，
训练脚本 `scripts/f1_ucloud_sim2real_train_fix2.sh`（种子用环境变量 `SEED`）；微调臂 `scripts/f1_ucloud_fix2_finetune.sh`（`--init`，3000 it）；
滑移结构臂 `scripts/f1_ucloud_fix2_td.sh`。训练侧补丁（奖励项、倾斜 DR 进观测）由脚本每次运行前自动打到 `/workspace/PartyMimic`
（`tools/patch_partymimic_fix2.py`）；训练中的奖励项量级由 `scripts/f1_fix2_hook.py` 打印（`[fix2-hook]` 行）。
队列脚本：`scripts/f1_ucloud_queue_fix2_c.sh`（种子重复与补齐的扫描档）。

**三种子结论（每个配置 3 个训练种子，规则与结果见 `docs/sim2sim_report_fix2.md` §9.9.1 / §9.9.2）**：没有配置 3/3 过 A1–A5
（旧包配置 2/3、D 1/3、F3 2/3、FT2 微调 2/3）；D、F3 相对旧包配置 12 项指标全部无可分辨差别，FT2 只有前倾增益 1 项。

| 目录（TAG） | 臂 | 相对旧包 `f1_dance_dr_v1_a50_s0_ucloud` 的改动 | 结果（CPU MuJoCo 部署图回放 v2.1，选定舞蹈；未注明处为 seed 0） |
|---|---|---|---|
| `f1_dance_drlite_a50_s0_ucloud/`（含 `last.pt`） | **D（回退包）** | 只把偏心 DR 收小（`dr_v1_lite`） | A1–A5 PASS；三种子下与旧包配置无可分辨差别（过门 1/3），不是对前漂的修复 |
| `f1_dance_drlite_k1_t1ft_a50_s0_ucloud/`（含 `last.pt`） | **FT2（试验包）** | F3 的权重 + IMU 倾斜 DR ±1° 进观测再训 3000 it | A1–A5 PASS；前倾增益 −0.78 °/°（三次微调一致，唯一复现的改善）；位移 / 滑移 / 跟踪与旧包无可分辨差别 |
| `f1_dance_drlite_k1_a50_s0_ucloud/` | F3 | D + 根 xy 位置核 0.25 @ σ 0.05 m | A1–A5 PASS；位移反而变大（13.1 cm）；μ=0.4 滑移最低（2.68 cm）；FT2 的起点 |
| `f1_dance_drlite_t1ft_a50_s0_ucloud/` | FT | D 的权重 + 倾斜 DR ±1° 再训 3000 it | A1–A5 PASS；joint_err 0.0511、单撑踝 0.0683、位移 12.5 cm；前倾增益 −0.76 |
| `f1_dance_dr_v1_rL2_a50_s0_ucloud/` | R-L2（L2） | 奖励：根 xy 核 0.5 @ σ 0.05 + 滑移惩罚 −2（dr_v1 不变） | A1–A5 PASS；位移 4.0 cm、滑移 +7 %、单撑踝 +11.8 %（单种子） |
| `f1_dance_dr_v1_L1_a50_s0_ucloud/` | L1 | 同上，核 0.25 + 滑移 −1 | A1–A5 PASS；位移 12.3 cm（不比旧包小）、joint_err +20 %、held-out A4 96.0/100 |
| `f1_dance_dr_v1_L3_a50_s0_ucloud/` | L3 | 同上，核 1.0 + 滑移 −4 | A1–A5 FAIL（held-out A4 96.3/84.3）；joint_err +30 %、单撑踝 +30 % |
| `f1_dance_dr_v1_r2a_a50_s0_ucloud/` | r2a | 奖励：根 xy 核 0.25 @ σ 0.15 + 根水平速度误差 −2 + 归一化滑移 −0.25 | A1–A5 FAIL；joint_err +38 %、单撑踝 +54 % |
| `f1_dance_dr_v1_r2b_a50_s0_ucloud/` | r2b | 同上，各权重 ×2 | A1–A5 PASS（91.2/100）；joint_err +51 %、单撑踝 +57 %（全部臂里最差）；位移 2.6 cm（单种子） |
| `f1_dance_dr_v1_s1_a50_s0_ucloud/` | S1 | 奖励：仅归一化滑移项 −0.25 @ v0 0.1（r2a 的滑移权重） | A1–A5 FAIL（held-out A4 64.1/53.5）；滑移 +14 %、滑移速度 −13 %、joint_err +23 % |
| `f1_dance_dr_v1_s2_a50_s0_ucloud/` | S2 | 同上，−1.0 | A1–A5 FAIL（53.7/53.9）；滑移 −5 %、滑移速度 −33 %、joint_err +33 %、单撑踝 +61 % |
| `f1_dance_dr_v1_sc1_a50_s0_ucloud/` | SC1 | 奖励：仅摆动净空项 −1.0（参考摆动时脚需高于 8 cm，`PM_F1_W_SWING_CLEAR`） | A1–A5 FAIL（held-out 93.3 / 81.5）；滑移 2.47 cm（+14 %，μ=0.4 +17 %）；joint_err 0.0474（+7 %）；训练侧把摆动脚抬到 7.8 cm，但滑移构成没变——无效（`docs/sim2sim_report_fix2.md` §7.3） |
| `f1_dance_dr_v1_td2_a50_s0_ucloud/` | TD2 | 奖励：仅触地前摆动足水平速度项 −4.0 @ v0 0.3（`PM_F1_W_TD_SLIP`） | A1–A5 FAIL（held-out 86.3 / 68.8）；滑移 1.93 cm（−11 %，μ=0.4 −3 %，μ=0.3 +30 %）；joint_err 0.0632（+43 %）、位移 18.8 cm——无效（阴性对照成立） |
| `f1_dance_dr_v1_tilt_a50_s0_ucloud/` | T0 | 倾斜 DR ±2° 进观测（`PM_F1_TILT_IN_OBS=1`） | 前倾增益 −1.0 → −0.10 °/°；held-out A4 77.1 / 49.8 → A1–A5 FAIL |
| `f1_dance_dr_v1_t1_a50_s0_ucloud_tilt/` | T1 | 倾斜 DR ±1° 进观测 | held-out A4 89.6 / 100 → FAIL；单撑踝 +13.5 %；前倾增益 −0.76 |
| `f1_dance_dr_v1_a50_s1_ucloud/` | 旧包配置 种子 1 | 同旧包配置（dr_v1 + 踝 ×0.5），seed 1 | A1–A5 PASS；joint_err 0.0500、末端位移 3.3 cm、前向速度偏差 −0.27 cm/s |
| `f1_dance_dr_v1_a50_s2_ucloud/` | 旧包配置 种子 2 | 同上，seed 2 | A1–A5 FAIL（held-out A4 96.4 / 77.1）；末端位移 12.7 cm |
| `f1_dance_drlite_a50_s1_ucloud/` | D 种子 1 | 同 D，seed 1 | A1–A5 FAIL（94.8 / 57.8）；速度偏差 +1.89 cm/s、末端位移 12.3 cm |
| `f1_dance_drlite_a50_s2_ucloud/` | D 种子 2 | 同 D，seed 2 | A1–A5 FAIL（69.1 / 76.3）；末端位移 4.0 cm、速度偏差 −1.32 cm/s |
| `f1_dance_drlite_k1_a50_s1_ucloud/` | F3 种子 1 | 同 F3，seed 1 | A1–A5 PASS（95.6/100）；末端位移 7.0 cm |
| `f1_dance_drlite_k1_a50_s2_ucloud/` | F3 种子 2 | 同 F3，seed 2 | A1–A5 FAIL（66.4 / 69.5）；末端位移 6.2 cm |
| `f1_dance_drlite_k1_t1ft_a50_s1_ucloud/` | FT2 微调 种子 1 | 同 FT2，微调 seed 1（自 F3 s0） | 坏策略：回放漂 76 cm、joint_err 0.0610、held-out A4 98.4 / 81.5 → FAIL；前倾增益 −0.77 |
| `f1_dance_drlite_k1_t1ft_a50_s2_ucloud/` | FT2 微调 种子 2 | 同 FT2，微调 seed 2（自 F3 s0） | A1–A5 PASS（97.6/91.2）；末端位移 7.0 cm；前倾增益 −0.78 |
| `f1_dance_drlite_k1_t1ft_f3s1_a50_s1_ucloud/` | FT2 微调（自 F3 s1） | F3 s1 的权重 + 倾斜 DR ±1° 再训 3000 it，seed 1 | A1–A5 PASS（96.8/100）；前倾增益 −0.83 |
| `f1_dance_drlite_k1_t1ft_f3s2_a50_s1_ucloud/` | FT2 微调（自 F3 s2） | F3 s2 的权重 + 倾斜 DR ±1° 再训 3000 it，seed 1 | A1–A5 FAIL（76.7/77.5）；前倾增益 −0.61 |

旧包本身的训练日志与 checkpoint 不在这里（`eval/f1_dance_dr_v1_a50_s0_ucloud/`，A22）。完整对比、选型规则和每项指标的出处：
`docs/sim2sim_report_fix2.md`；三种子汇总 `eval/f1_sim2real_fix2/v21/seeds3_summary.md`；原始评估 JSON：`eval/f1_sim2real_fix2/v21/`（CPU）
与 `eval/f1_sim2real_fix2/native/`（训练栈）。
