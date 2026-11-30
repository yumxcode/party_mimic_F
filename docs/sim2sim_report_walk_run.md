# 走 / 跑 / 合一 PartyMimic 跟踪器：数据、训练与 MuJoCo sim2sim 验收报告

日期：2026-11-30 · 仓库 `~/code/party_mimic_F`（main）· 平台 gradmotion（1× RTX 4090D 24 GB / 任务）· 机器人 F1 29DOF（`assets/f1/f1_party.xml`，项目 kp/kd）· 算法 PartyMimic main@0c17a63 默认配方（12k it / 4096 envs，与舞蹈线同配置）。

> 本报告是舞蹈线报告 `docs/sim2sim_report.md` 的续篇。舞蹈线交付物不动（`backup/dance_delivery_20261128/`，`docs/dance_backup_manifest.md`）。

## 0. 结论（训练与验收完成后填写）

（待填）

## 1. 数据

| 项 | 内容 | 依据 |
|---|---|---|
| 来源 | Lee-Weather/UMR `umr_data/F1/` 129 段（11-30 下载到 `data/umr_f1/`）+ 本机 UMR 自行重定向 42 段（ACCAD Male2Running 13、Female1Running 8、CMU 跑/慢跑 14、CMU 快走 7） | `docs/walk_run_data_budget.md` §3、§5 |
| 资产一致性 | UMR 的 F1.5 MJCF 与本项目 F1_29DOF：关节名/轴/限位/零位完全一致，腿部 FK 到 mm 级一致；腰/臂链低 8.6 cm（不影响关节角）；质量 35.03 vs 32.22 kg | `docs/walk_run_gates.md` §1、`work/umr_api/` |
| UMR 自行重定向 | 本机 CPU（`work/umr_venv`，py3.11 + torch cpu），UMR main@f1dd366，SMPL-X neutral（复制为三性别）、对应关系 slots c4eb7419e9、`smplx_parts_segm.pkl`；对官方 M2_C3_run 的复现：根位置差 4.7 mm、关节差均值 0.028 rad | `work/umr_batch_retarget.sh`、`work/umr_batch_retarget.log` |
| 九门（原始） | **0/129 通过**：门 7 支撑期平贴率中位 56%（走）/50%（跑），门 9 双侧内收 54%/39%、踝距/髋宽 0.84/0.94，门 8 肘顶限位、腕噪声、肩 roll 贴 0 | `work/umr_gates.json` |
| 走跑配方 | `tools/f1_walkrun_recipe.py`：手臂修整（肘 ≤108°、肩 roll ≤−8°、臂低通 σ 0.08 s、腕低通 ×0.8 缩放）→ hip roll 外展 9° + 根高重参考 → 逐帧根接地（UMR 轨迹滤波把骨盆起伏抹平，支撑脚悬空 1–4 cm）→ v6 支撑期压平（逐帧 2×2 增益，3 次迭代 ×2 遍，摆动沿 3 帧也压平，11 帧平滑）→ 抬根 | `docs/walk_run_gates.md` §2 |
| 走跑口径 | 门 9：双支撑帧 <10 时只判 hip roll 内收；门 8：源数据已把腕顶在限位 ≥90% 帧时豁免反钉死项。阈值不变 | `docs/walk_run_gates.md` §3 |
| 入库 | 整段过门或 4 s 滑窗（步 1 s，≥2.5 s）；跑段 v_mean ≤2.4 / v_p95 ≤2.7 m/s（F1 包络）；留出走 2 段、跑 2 段 | `tools/f1_build_walk_run_library.py` |
| **走库** | `data/motions/f1_walk/` **71 段 / 385 s**，v_mean 0.15–1.59 m/s；UMR 现有 64 段 363 s + 自行重定向 7 段 22 s；直线 / 转向 / 倒退 / 侧步 / 弧线 / 慢走 | `docs/retarget_gate_table_walk_run.md` |
| **跑库** | `data/motions/f1_run/` **32 段 / 112 s**（含 24 s CMU 跑步机原地跑）；旅行跑 0.36–2.40 m/s 约 87 s；UMR 现有 13 段 + 自行重定向 19 段 | 同上 |
| 合一库 | `data/motions/f1_all/` = 走 71 + 跑 32 + 舞 49 = 152 段 | `data/motions/f1_all/manifest.json` |

### 1.1 数据量的如实说明

- 跑步旅行数据约 87 s（AMP 线评估要求 ≥3 min），低于预算目标（120–180 s）；UMR 可行的中速跑步源（ACCAD Male2/Female1 转向跑、CMU 慢跑）已全部重定向，更快的源（CMU 09_xx、ACCAD C3/S008，机器人速度 2.4–3.5 m/s）超出 F1 硬件包络未入库。
- 走跑配方的代价：支撑期无足跟-足尖滚动（平脚掌步态）、站距比人源宽约 14 cm、腕幅度 ×0.8；与舞蹈 v6 的取舍同类。
- 走跑库远小于论文 41 h；预期是"复现这批走/跑片段"而非零样本跟踪任意走跑。

## 2. 验收门（预注册）

`docs/acceptance_plan_walk_run.md`：W1–W9 / R1–R9，判定对象走 4 训练段 + 2 留出、跑 4 训练段 + 2 留出（`docs/walk_run_accept_clips.json`）。工具：`tools/f1_sim2sim.py`（CPU MuJoCo）+ `tools/check_motion_f1.py`（A4/A5）+ `tools/f1_gait_metrics.py`（滑移 / 抬腿 / 步频 / 腾空 / 速度），判定脚本 `tools/f1_acceptance_walk_run.py`（阈值与计划文档交叉核对）。

## 3. 训练任务

| 任务 | 账号 / 项目 | 库 | 配置 | 结果 |
|---|---|---|---|---|
| **TASK_20261130_100** `f1_walk_s0` | 82 / PRO_20261128_001 | f1_walk 71 段 | 12k it / 4096 envs / seed 0 | （待填） |
| **TASK_20261130_102** `f1_run_s0` | 86 / PRO_20261130_008 | f1_run 32 段 | 同上 | （待填） |
| TASK_20261130_101 | 84 | — | run 报余额不足，未运行（草稿） | — |
| 合一 `f1_all_s0` | （待填） | f1_all 152 段 | 同上 | （待填） |

## 4. sim2sim 验收结果

（待填）

## 5. 原生 mjlab 交叉核对

（待填）

## 6. 合一模型对走 / 跑 / 舞的覆盖

（待填）

## 7. 对比视频

（待填）

## 8. 披露与未完成项

（待填）
