# 走 / 跑 / 舞数据需求估算与盘点（要求 2 第一步）

日期：2026-11-30 · 依据：`docs/partyMimic_data_requirements.md`（PartyMimic 数据形态与数据量结论）、A17 调研 `~/code/f1_upper_layer_survey/F1_PartyMimic_上层算法选型调研.md`（Phase 0 通用跟踪器建议与数据瓶颈结论）、AMP 线 `~/code/X1_29_AMP/acceptance/F1W_RUN_DATA_ASSESSMENT.md` / `F1W_RUN_SPEED_TARGET.md`（跑步数据量与 F1 速度包络）、SMP 线 `~/code/X1_SMP/docs/SMP_PLAN.md`（行走速度带与片段数）、UMR 仓库 `umr_data/F1/`（现有 129 段，11-30 盘点）。

## 1. PartyMimic 需要什么、需要多少

| 项 | 结论 | 依据 |
|---|---|---|
| 形态 | 每 clip 一个 npz：`fps=50`、`joint_pos [T,29]`（F1 MJCF 顺序 腿→腰→臂）、`body_pos_w/body_quat_w` 的 body 0 = 骨盆；其余 body 由 FK 算 | `docs/partyMimic_data_requirements.md` §2 |
| 策略形态 | **单策略覆盖整个动作库**（`--motion_dir` 一个目录） | 同上 §1 |
| 数据量 | 论文 41 h / 10,745 段是"通用跟踪"的配方而不是下限；`--init` 微调几段即可。本项目的决定因素是**过门时长与 1 s bin 覆盖**：舞蹈 49 段 232 s 已在 CPU MuJoCo 上 4/4 过预注册门 | 同上 §3；`docs/sim2sim_report.md` §11 |
| A17 的判断 | Phase 0 "F1 通用跟踪器"：候选 8–15 h，九门后预计 3–8 h（按舞蹈产率保守估计）；**真正瓶颈是重定向质量门与许可**，并指出"脚掌平贴率 90% 对跑步不适用，应为走/跑单独设门" | A17 §0 第 6 条、§5.2、§6.1 |

## 2. 走、跑各自的数据量依据（此前 SMP / AMP 线）

| 技能 | 速度带（机器人系） | 片段数 / 时长 | 依据 |
|---|---|---|---|
| 行走 | **0.40–1.30 m/s**（数据审计带，SMP 线定稿）；快走可到 1.6 | 40–80 段过门走类段（SMP 计划，含转向/倒退）；AMP 跑步库另配 6–10 条行走锚（0.4–1.3 m/s） | `X1_SMP/docs/SMP_PLAN.md` §4；`F1W_RUN_DATA_ASSESSMENT.md` 结论段 |
| 跑步 | Froude 分界 **1.68 m/s**（腿长 0.573 m）以上才叫跑；F1 训练命令带 **[0.2, 2.2] m/s**；冲刺 2.0–2.5 可达；**≥3.0 m/s 超 hip 130 N·m 与膝 90° 限位，不可行** | 8–14 条跑步片段（源+镜像 16–28），单条 ≥10 s，**总时长 ≥3 min**，速度连续覆盖 1.2→3.0（人源带；按 F1 包络上沿收到 ~2.4） | `F1W_RUN_SPEED_TARGET.md` 计算依据 1、3、6 与"速度目标"；`F1W_RUN_DATA_ASSESSMENT.md` 结论段 |

跑步数据的关键不是规模而是**速度覆盖与风格同质性**（AMP 评估：单条 15–30 s 跑步即可驱动 3–5 m/s；演示速度谱须覆盖并略超命令带上沿）。对 PartyMimic（跟踪器而非 AMP），同理：库里要有足够多的跑步 1 s bin，覆盖 F1 可行的 1.2–2.4 m/s。

## 3. 现有 UMR 数据盘点（`data/umr_f1/`，129 段，11-30 下载）

来源：Lee-Weather/UMR `umr_data/F1/`（README 记 129 段 / 92,082 帧）。全部 `qpos (T,36)`，URDF 关节顺序（腰→臂→腿），帧率 30/50/60/90/120。`robot_xml` 指向 F1.5 版资产；资产一致性核对见 `docs/walk_run_gates.md` §1。

| 目录 | 段数 | 时长 s | 速度均值范围 m/s（骨盆水平） | 内容 |
|---|---:|---:|---|---|
| accad_walking | 5 | 29.6 | 0.38–1.60 | 起步/停步/前进/倒退/快走 |
| accad_walking_extra | 24 | 187 | 0.19–0.92 | 转向 45/90/135/360、倒退、换向（Female1/Male1/Male2） |
| lafan1_locomotion | 14 | 91 | 0.17–0.68（走）/1.64–2.31（跑） | slow walk/arc/pause-restart/walk + run_moderate/run_fast |
| cmu_locomotion | 4 | 38 | 0.24–0.40 | 慢走 |
| hdm05_locomotion + candidates | 14 | 47 | 0.09–0.44 | 前后左右定向走、pivot/侧步/斜向 |
| cmu_capability_candidates | 17 | 45 | 0.06–0.49 | pivot/弧线/侧移 |
| 100style_locomotion | 4 | 20 | 0.30–0.37 | 左右侧移 |
| accad_general | 2 | 15 | 0.01–0.06 | 站立/摆动 |
| **accad_running** | 12 | 45 | 0.68–**3.45** | ACCAD C2–C7、M2_C1/C3/C4/C5、S008 Run、S009 Sprint |
| accad_capability_candidates（含 _deferred） | 28 | 95 | 0.03–2.45 | 倒跑、快侧步、武术进退、sway；其中跑步相关 ~8 段 ~30 s |
| lafan1_recovery | 2 | 20 | 1.09–1.50 | 推扰恢复 |
| 其它 | 3 | 256 | — | 起身、踢腿、舞蹈（不入走跑库） |

### 3.1 跑步速度与 F1 包络对照（关键）

| 片段 | v_mean | v_p95 | 判定 |
|---|---:|---:|---|
| C3_Run | 3.45 | 3.84 | 超 F1 可行上沿（≥3.0 髋 130 N·m 不足）→ **不入门** |
| S008_Run1 | 2.43 | 4.00 | 峰值 4.0 → **不入门** |
| M2_C3_run | 2.57 | 2.98 | 冲刺级上沿 → **不入门**（备选：仅作可视化参考） |
| LAFAN_run_fast | 2.31 | 2.70 | 可达域上沿（2.0–2.5）→ 入门但标注 |
| C7_run_backwards / C9 / C10 | 1.88–1.97 | 2.5–3.4 | 倒跑，入门（p95 高，标注） |
| S009_Sprint1 / M2_C5_walk_to_run | 1.82–1.83 | 2.45–2.85 | 入门 |
| LAFAN_run_moderate / M2_C4 / C4_Run_to_walk | 1.37–1.64 | 1.9–2.3 | 入门（核心速度带） |
| C5_walk_to_run / C2_Run_to_stand / M2_C1 / C6 / C8 | 0.68–1.25 | 2.1–3.1 | 过渡段，入门（含起跑/停跑） |

**可行速度内的跑步时长约 50–60 s（含过渡段），纯跑稳态 < 30 s**，远低于 AMP 评估的 ≥3 min。这是本任务"数据不够 → 自行重定向"的触发条件（用户补充：优先 UMR 自行重定向，GMR 备选）。

### 3.2 九门现状（`work/umr_gates.json`，50 Hz 重采样后，未做任何修正）

**0/129 通过**。失败原因（逐门计数见 `docs/walk_run_gates.md`）：
- 门 7 平贴率：UMR 走跑数据保留了人源的足跟触地（sole pitch −10～−23°）与足尖离地（+30～+36°）滚动，按"触地连续 ≥5 帧"的支撑期定义，走 46–75%、跑 0–90%。
- 门 9 站距：UMR 把人源较窄的膝/踝位置映射到髋更宽的 F1，双腿 hip roll **持续内收 ~7.5°**（左 −7.5°/右 +7.8°），且人行走自然窄步幅使双支撑踝距/髋宽 mean ~0.8（舞蹈标定门 ≥1.15 不适用）。
- 门 8 手臂：跑步段肘 pitch 被顶到 +114.6° 限位（100% 帧），腕关节速度噪声（5–19 rad/s，限 2.5）；行走段多数是肩 roll 贴 0（手臂自然下垂 = F1 肩 roll 限位 0）。
- 门 1/2/3/5/6 基本干净（ground ≥ −0.013；self 除 1 段；limits 0；height 正常）。

## 4. 数据预算（定稿）

| 技能 | 目标时长（过门） | 片段数 | 速度覆盖 | 来源 |
|---|---:|---:|---|---|
| 行走 | **≥150 s**（目标 200 s） | ≥25 | 0.3–1.6 m/s；直线 + 转向 + 倒退 + 侧步 | UMR 现有（accad_walking/_extra、LAFAN walk、CMU、HDM05）经走跑配方修正后入库；held-out 另留 2 段 |
| 跑步 | **≥120 s**（目标 180 s = AMP 评估的 3 min） | ≥12 | 1.2–2.4 m/s 为主，含起跑/停跑/倒跑过渡 | UMR 现有 ~50 s + **UMR 自行重定向** ACCAD Male2Running（C1/C3/C4/C5/C6–C9/C11–C17/C18/C19）与 Female1Running C11–C16、CMU 中速跑（16_35、accM_C3/C4/C5、h4d 跑步机）补 ≥70 s；held-out 另留 2 段 |
| 舞蹈 | 232 s（不变） | 49 + 1 held-out | — | `data/motions/f1/`（v6 配方） |
| 合一库 | 走 + 跑 + 舞 | — | — | `data/motions/f1_all/`（独立目录，不改舞蹈库） |

预算依据汇总：行走目标取 SMP 计划 40–80 段的下限（≥25 段）与舞蹈线已验证可训的 232 s 量级；跑步目标取 AMP 评估的 ≥3 min / 8–14 段；两者都以"九门全过"为入库前提，不过门不计入。

## 5. 源数据可得性（UMR 自行重定向的输入）

| 资源 | 本机位置 | 状态 |
|---|---|---|
| UMR 代码 | `work/UMR`（Lee-Weather/UMR main@f1dd366 克隆）+ `~/code/UMR_weilai`（用户 fork，含 sample_data） | 可用 |
| 对应关系模型 | `~/code/UMR_weilai/output/correspondence_weichai_f1_29_smplx_neutral_betas_c4eb7419e9/correspondence_slots_final.npz` | 与 `configs/weichai_f1_29_base.json` 一致（neutral betas，跨源复用） |
| SMPL-X 模型 | `~/code/Beyondminic-Weilai-X1/GMR/assets/body_models/smplx/SMPLX_NEUTRAL.pkl` | 仅 neutral（配置用 neutral 模板，够用） |
| ACCAD 源（SMPL-X stageii，含 gender/betas 16/trans/poses 165） | `~/code/UMR_weilai/sample_data/ACCAD/*_c3d/*_stageii.npz`（491 MB，Walking/Running/General/Gestures/MartialArts × Female1/Male1/Male2） | 可用；`batch_*.py` 用的就是这些文件 |
| CMU / H4D 源（SMPL-X stageii，10 betas） | `~/code/X1_29_AMP/data/amass/CMU/*_stageii.npz`（run_09_xx、35_xx、16_35、accM_C3–C5、h4d_s1/s3/s4 等） | 可用；与 ACCAD 格式同为 SMPL-X G |

## 6. 风险

- UMR 重定向在本机（macOS，CPU）或 gradmotion（Linux/CUDA）的运行环境尚未搭建；本文件写于尝试之前，结果记入 `docs/walk_run_gates.md` 与 `docs/sim2sim_report_walk_run.md`。
- UMR 输出与人源一样带足跟/足尖滚动与 hip roll 内收，入库前必须走同一套"走跑配方"修正并过九门（与舞蹈 v6 同一思路），见 `docs/walk_run_gates.md`。
- 速度：CMU 09_xx 族人源 3.5 m/s → 机器人 2.4 m/s 处于 F1 包络上沿，仅作补充；ACCAD 跑步以 1.4–2.4 m/s 为主。
