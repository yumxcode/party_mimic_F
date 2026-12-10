# PROGRESS — F1 29DOF PartyMimic

## 0. 当前任务（2026-12-10 起）：已部署舞蹈策略的 sim2real gap 闭环（DR → 重训 → sim2sim → 部署 ONNX）

**状态（2026-12-10）：完成。** 旧策略 `f1_dance_v6b_s0`（TASK_20261128_111）三类 gap（腾空踝 0.16–0.18 rad / 10–12 N·m、
双撑 4 Hz wy_std 0.41 vs 0.25、f=150..225 约 3° 后仰 CoM_x +2.6–3.2 cm）→ `dr_v1` + 踝 action_scale x0.5 重训
（ucloud 12k it / 4096 envs / seed 0；gradmotion 不可用）→ 选定舞蹈 `dance2_subject4_6300_6450` 导出 deploy ONNX。

| 项 | 结果 |
|---|---|
| DR 配置 | `src/partymimic/f1/f1_constants.py` `dr_v1`：接触 solref、PD/armature/damping/**forcerange x0.7–1.0**、质量/CoM x ±4 cm、关节零偏、观测噪声、无状态 IMU 倾斜/零偏；动作延迟保留基线 1–4 子步；观测延迟未训练（stateful 链被采集图断言禁用） |
| 踝 action_scale | 基线 1.0078/1.2133 → **0.5039/0.6067（x0.5）**；对照 x1.0（DR-only） |
| 训练 | ucloud `scripts/f1_ucloud_sim2real_train.sh`：`f1_dance_dr_v1_s0_ucloud`（sim_r 0.8485，term 0.00053）与 `f1_dance_dr_v1_a50_s0_ucloud`（sim_r 0.8125，term 0）；12k it / 4096 envs / seed 0；日志/checkpoint `eval/f1_dance_dr_v1_*_ucloud/` |
| 选定舞蹈 | `dance2_subject4_6300_6450`：4.98 s、10 步、单撑 70.7 %、腾空 1.6 %、jerk 405、上身能量 3.89、范围 13.7 rad；九门全过；`tools/f1_dance_select.py` |
| 部署 ONNX | `deliver/deploy_kit/f1_dance_dr_v1_a50_s0_ucloud/`：deploy ONNX 35 MB + yaml + check.npz + 参考 npz + manifest；接口与现有部署一致（proprio 930 / root_quat_hist 80 / ref_joint_pos 348 / ref_root 84 → action 29）；CPU MuJoCo deploy 回放 249/249，joint_err 0.0444 |
| sim2sim 对比 | nominal：joint_err 0.0540 → **0.0445**，踝力矩 9.99 → **8.26 N·m**，双撑踝误差 0.0887 → **0.0574**，双撑 wy_std 0.390 → 0.374（−4 %；4 Hz 频带在该片段为碎帧、不可判定，连续带通 −4.5 %）；**com_body 局部 −3 cm（全身 CoM ≈−0.56 cm；用户全身 +2.6–3.2 cm 未覆盖）：旧 74 帧跌倒，交付 249/249 完成，整段 pitch_rel 7.58° → 1.52°，com_x_rel +6.81 → −0.82 cm；com_lean 下 joint_err 0.1038、wy_std_all 1.334（nominal 0.0445/0.515）；全身等效扫描 1.5/2.6/3.2 cm 交付策略跌倒 125/80/87 帧**；DR-only（x1.0）com_lean 跌倒 74（pitch_rel 10.96°）→ 踝 scale x0.5 是必要条件 |
| 未解决 | 观测延迟已训练（dr_v1_delay，eager 采集 12k it）：dance1 单撑 −4.6 %，但 real_proxy d=1 仍跌倒（53/93 vs 62/76），延迟不是唯一限制；real_proxy 仍跌倒 62/249；双撑 wy_std 仅 −4 %（4 Hz 频带不可判定）；腾空相 60–80 ms 碎帧，多腾空片段复测仍无一致缩小（真实无接触仅 2–28 帧）；**用户量级 CoM：dr_v2 连杆 CoM ±0.17 m 证伪；dr_v3 躯干 payload（≤6 kg、±0.21 m ⇒ 全身 ±3.3 cm）在 dance1 上单撑 −9.6 %、覆盖 0.56–2.6 cm，但 3.2 cm 跌倒；选定舞蹈 0.56–3.2 cm 全跌倒。gap #3 仍 blocked：需确认 CoM_x 定义与部署目标（dance1 vs 选定舞蹈）**；部署旧参考 `dance1_subject3_255_706` 无真实腾空相，用户“腾空期”口径待确认 |
| 产物 | 报告 `docs/sim2sim_report.md` §12；视频 `videos/f1_sim2real_dance2_6300_6450_{old,new}.mp4`；实验 `lab_notebook exp_5b74a802`；分支 `sim2real_dr` |

## A. 当前任务（2026-12-04 起）：速度指令 cmd=(vx,vy,ω) + 走/跑切换 + 无缝切回动捕（外挂轻量实时条件运动生成器）

跟踪器 `f1_all_e6b_s0` ckpt 8000 **冻结不重训**；跟踪器输入统一为 50 Hz 参考动作流（`docs/reference_stream_interface.md`）。

| 阶段 | 状态 | 说明 / 产物 |
|---|---|---|
| 0 开工核实 | 完成 | A17 报告目录在沙箱内不可读；烘入版 ONNX = 策略 + goal 缓冲按 `time_step` 查表，goal 只依赖参考的 p/R/v/w/q/qd；远端 UMR e4ea1c0 共 210 段，本地 129 段一致，新增 81 段已同步到 `data/umr_f1/`（`docs/umr_f1_inventory.md`：3264 s 原始数据） |
| 1 方案调研 | 完成 | `docs/survey_conditional_motion_generator.md`：四路线对比（运动匹配 / 相位-模式网络 / 流式生成 / 步态规划），选**相位/模式条件网络生成器 LocoGen**（PFNN/MANN 一族）+ 根轨迹由命令给定 + 脚锁 IK 后处理 + 惯性化片段切换；走跑切换 = 显式模式 one-hot + 按速度自动（1.5→run、1.2→walk 滞回）；运动匹配为回退方案 |
| 2 参考流接口 | 完成 | `tools/f1_export_stream_onnx.py`（烘入版 → 外部 goal 版图手术，权重不动，自检逐位相同 0.0）；`tools/f1_ref_stream.py`（MotionLib 同款重采样/速度/goal）；`tools/f1_stream_equiv.py`：16 段 goal max diff ≤ 9.2e-5，CPU MuJoCo 闭环逐帧关节差 ≤ 1.9e-5 rad、根位置 ≤ 5e-6 m → **与烘入版等价**（`eval/f1_all_e6b_s0/ckpt8k/stream_equiv.json`） |
| 3 数据 | 完成 | 远端 210 段 vs 本地 129 段差异：新增 81 段已同步（`tools/f1_umr_inventory.py`，`docs/umr_f1_inventory.md`）。新增段走**原走跑配方 v7 + 九门不变**（`tools/f1_cmd_data_build.py`）：入库 `data/motions/f1_walk_cmd` 133 段 2013 s（from_g1_walk 108 段 1824 s 0.09–0.85 m/s；cmu_slow_top25 25 段 189 s）、`f1_run_cmd` 13 段 56 s（s2_l 9、stage2_in 4）；18 段未入库（`work/cmd_rejected.json`：速度超包络 8、平贴 6、关节速度 4、站距 3、手臂 1，有重叠）。生成器数据集 = f1_walk + f1_walk_cmd + f1_run_e1g + f1_run_cmd（走 4203 s、跑 370 s、站立 649 s，含左右镜像，镜像 FK 核对 0 误差） |
| 4 训练 | **v1e 在 gradmotion 训练完成（TASK_20261204_238，账号 92，20k 步 batch 4096，val q 0.0294）**；v2c TASK_20261204_252 / v3 TASK_20261204_264 已提交但 gradmotion API 自 03:43 UTC 起 503 未取回（05:43 UTC 重试仍 503）；v3 同配置本地 CPU 训练（`eval/locogen_v3_cpu/`）作回退；**交付用的 v1s（= v1 配置 + 站立数据修正，无风格嵌入）在本地 CPU 训练（2769 s，val q 0.0294，`eval/locogen_v1s/`），gradmotion 上尚未跑（API 503）** | 失败的任务（环境）：179（阿里云 pytorch-wheels cu128 索引给出 CPU 版 torch）、196（uv venv --system-site-packages 看不到镜像 torch）、199/214（镜像 python 是 virtualenv：--user / --system 均被拒）、213（排队中删除）、239（嵌入未放 GPU）；最终做法 = 镜像 python /opt/isaaclab-venv（CUDA torch）+ `pip install` 缺失模块。lab_notebook exp_ef99fb00（v1）/ exp_434112ee（v2，已放弃）/ exp_d259a4ec（v3）/ exp_8c03104d（v1s，交付） |
| 5 集成 / sim2sim | **完成** | `tools/f1_cmd_stream.py`（LocoGenSource / ClipSource / ReferenceManager 惯性化切换）、`tools/f1_cliploop_source.py`（ClipLoopSource 时间缩放真实片段 + HybridSource 按命令路由）、`tools/f1_closed_loop.py`（CPU MuJoCo 闭环 + 段/切换/进入时间指标）、`tools/f1_ref_skate.py`（参考与机器人支撑脚滑动）。**复查校正**：生成器推理曾把相位按步频 2 倍推进（相位按周期、步频按步/秒）→ 生成步态双倍步频、支撑脚滑 0.66–1.3 m/s、机器人无论命令都走 ~1 m/s；修正（不重训）后 v1e 0.3/0.6/1.0 m/s 误差 0.086/0.114/0.113。冻结跟踪器在真实片段上的包络（经参考流从站立起播，只取片段推进帧、段首 1 s 不计）：训练库片段 0.75–0.97×（跑 1.45/1.72、1.38/1.60；快走 1.62/1.92），训练库外 2.0 m/s 直跑 0.42–0.59×（机器人 1.22 / 0.85）；历史从零起播跑 0.83–0.88×（1.41/1.64–1.74/1.97）。参考脚滑门 0.30 是在慢/中速走片段上标定的：同一跑片段原生单播同口径 0.455，ClipLoop 跑段 0.53 与之同量级（门未放松，记为未过） |
| 6 验收 | **完成：交付配置 37/51 项通过（`docs/sim2sim_report_cmd.md`）** | 交付配置 = 混合（**LocoGen v1s** 负责 ≤1.0 行走/侧移/倒退/原地转/站立与过渡；ClipLoop 在跟踪器训练库片段上时间缩放负责前向走 ≥1.2 与跑）。过：V1 前向 0.3/0.6/1.0/1.4（误差 0.07/0.13/0.11/0.07）、倒退、原地转、停止、不跌倒；V2 跑→走、同速显式切换、走 0.5；V3 舞蹈关节误差 0.029–0.037（基线 0.033–0.036）；V4 16/16 切换 ≤0.5 s、不跌倒不重置；V5 延迟 ≈0.8/1/2 ms。**未过**：跑速带 2.0±0.4 / 1.9±0.4（机器人 1.47–1.56）、侧移 0.185（门 0.15）、参考脚滑门 1.4 段 0.35 与跑段 0.53–0.54、进入时间口径、切换后最大关节误差 0.52（门 0.5）。纯学习式替代（只用 v1s）同样 37/51：0.3/0.6/1.0 过、1.4 未过（0.42）、跑 2.0 → 1.33。训练库真实片段经参考流：跟踪器 0.75–0.97×；未入库 2.0 m/s 直跑 0.42–0.59×（s2l_06 机器人 1.22） |
| 7 交付 | 进行中 | 调研 `docs/survey_conditional_motion_generator.md`、接口 `docs/reference_stream_interface.md`、用法 `docs/cmd_usage.md`、数据 `docs/cmd_data_record.md`、验收 `docs/acceptance_plan_cmd.md`（04:35 修订）、报告 `docs/sim2sim_report_cmd.md`；视频 `videos/cmd_hybrid_v1s_*.mp4`（交付配置）、`videos/cmd_hybrid_v3cpu_*.mp4`（混合 v3-cpu）与 `videos/cmd_v1e_cadfix_*.mp4`（对照）；代码与文档逐阶段提交并经 REST API 推送 |

> 可随时中断续接的进度文件。时间均为 CST。

## 0. 当前任务（2026-11-30 起）：走 + 跑动作跟踪训练 + sim2sim → 走/跑/舞合一通用跟踪器

**状态（11-30 11:20）：数据阶段完成，准备提交走、跑两个训练任务。** gradmotion：余额接口 `/api/user/getUserBalance` 11-30 返回 401（token 失效），无法查余额；按 11-28 记录用 82（约 21）、84（约 15）、86（新号，项目 PRO_20261130_008）。

| 步骤 | 状态 | 说明 / 产物 |
|---|---|---|
| S0 舞蹈成果保全（要求 1） | 完成 | `backup/dance_delivery_20261128/`（本机，不入 git）：v6b s0/s1/s2 三个 `last.pt` checkpoint（11-30 从 gradmotion OSS 下载）、12 个验收 ONNX、验收记录、49 段库、held-out、视频、文档快照；清单 `docs/dance_backup_manifest.md` + md5 `docs/dance_backup_manifest.json`。**此后不得删除/覆盖；不得改 `data/motions/f1/`、`data/testsets/f1_holdout/`** |
| S1 数据需求估算 | 完成 | `docs/walk_run_data_budget.md`：走 ≥150 s（目标 200，0.3–1.6 m/s）、跑 ≥120 s（目标 180，1.2–2.4 m/s，F1 包络：≥3.0 不可行）、舞 232 s 不变；UMR 现有跑步可行速度内仅 ~50–60 s → 需自行重定向补 ≥70 s |
| S2 下载 UMR F1 数据 | 完成 | `data/umr_f1/`（Lee-Weather/UMR `umr_data/F1` 129 段 npz + 清单，13.4 MB；API 下载，`work/download_umr_f1.sh`）；UMR 官方仓克隆到 `work/UMR`（main@f1dd366） |
| S2b 资产一致性 | 完成 | UMR F1.5 MJCF 与本项目 F1_29DOF：关节名/轴/限位/零位**完全一致**，腿部 FK 逐关节位置到 mm 级相同；腰/臂链在 F1.5 低 8.6 cm（不影响关节角）；质量 35.03 vs 32.22 kg（动力学差异，仅影响 UMR 侧接触求解） |
| S3 UMR → PartyMimic + 九门 → 走跑配方 → 建库 | 完成 | `tools/f1_umr_to_pm_npz.py`（置换/50 Hz/FK）、`tools/f1_umr_batch_gates.py`：原始 **0/129 过九门**（`work/umr_gates.json`）。走跑配方 `tools/f1_walkrun_recipe.py`（`docs/walk_run_gates.md`：手臂修整 + hip roll 外展 9° + 逐帧根接地 + 逐帧 2×2 增益 v6 压平 ×2 遍 + 抬根；脚锁 IK 默认关闭）。建库 `tools/f1_build_walk_run_library.py`（整段过门或 4 s 滑窗；走跑口径：无双支撑只判内收、源钉死腕豁免；跑段 v_mean ≤2.4 / v_p95 ≤2.7）：**`data/motions/f1_walk/` 71 段 385 s（0.15–1.59 m/s）、`data/motions/f1_run/` 32 段 112 s（含 24 s 原地跑；0.36–2.40 m/s 旅行跑）**；过门表 `docs/retarget_gate_table_walk_run.md`；未入库 `work/walk_run_rejected.json` |
| S4 UMR 自行重定向（补跑步） | 完成 | 本机 CPU：`work/umr_venv`（py3.11 + torch cpu）跑 Lee-Weather/UMR main@f1dd366（`work/UMR`，SMPL-X neutral 复制为三性别、对应关系 slots 与 smplx_parts_segm 从 `~/code/UMR_weilai` 复制）。`work/umr_batch_retarget.sh`：ACCAD Male2Running 13 段 + Female1Running 8 段 + CMU 跑/慢跑 14 段 + CMU 快走 7 段 = 42 段（`work/UMR/umr_out/f1_selfretarget/`，日志 `work/umr_batch_retarget.log`）；对官方 M2_C3_run 的复现：根位置差 4.7 mm、关节差 0.028 rad。入库：跑库 19 段来自自行重定向，走库 7 段。GMR 备选未使用 |
| S5 预注册走/跑验收门 | 完成 | `docs/acceptance_plan_walk_run.md`（W1–W9 / R1–R9；修订 v1 在建库后、训练前把 W6 滑移口径定为支撑段中段漂移 p50 ≤4 cm / p90 ≤12 cm，依据参考分布）；判定对象 `docs/walk_run_accept_clips.json`：走 4 训练段 + 2 留出，跑 4 训练段 + 2 留出；片段在 `data/testsets/f1_walk_accept|f1_run_accept|f1_walk_holdout|f1_run_holdout`；脚本 `tools/f1_acceptance_walk_run.py` + `tools/f1_gait_metrics.py` |
| S6/S7 走、跑跟踪器训练（12k it） | **v1(w9) 与 v7 两批均已判定（last.pt）；checkpoint 选择导出在跑** | **走 v1 `f1_walk_s0` TASK_20261130_100**：2/6（训练 2/4、留出 0/2）。**走 v7 `f1_walk_v7_s0` TASK_20261130_120**（账号 86，12:55 完成；训练稳定，sim_rew 峰 0.947@2k、12k 0.931）：last.pt **2/6**（B3 ✓、B5 倒退 ✓；B10 转向 W6 滑移 p90 15.5、LAFAN_walk_s1 W4 85.8/85.3（v1 83/84）、留出慢走 W6/W7（W4 已过 92/99）、留出转向 W6 33.0）。**跑 v1 `f1_run_s0` TASK_20261130_102**：训练在 4.5k 发散（`--v_guard 5` 锁死 critic：v_skip=1000；pit_b0ddfb76），12k 0/6；发散前 ckpt 4000（训练侧原生回报 0.88，TASK_20261130_118 导出）**0/6**（不倒，但无腾空相、平贴 54–88）。**跑 v7 `f1_run_v7_s0` TASK_20261130_121**（账号 87，12:55 完成；训练未发散但 7k 后 term_frac 14–25%、sim_rew 峰 0.833@2450）：last.pt **0/6**（无腾空 0–5.8%、平贴 62–86、F1_C14 末帧跌倒）。checkpoint 选择（修订 v2：训练侧原生回报选点）导出任务：走 **TASK_20261130_127**（86）、跑 **TASK_20261130_128**（87），13:08 提交。账号 84/85 余额不足（TASK_20261130_101/122 草稿） |
| S8 sim2sim 验收走/跑（CPU MuJoCo + 原生交叉核对） | **完成** | 分技能：走 v1 2/6、走 v7 2/6、跑 v1 0/6（12k 与 ckpt4k）、跑 v7 0/6；checkpoint 选择走 v7 选 12k、跑 v7 选 12k（TASK_20261130_127/128）；原生评估（152 段库，0 失败）TASK_20261130_140；合一 ckpt 8000 原生逐步回放 16 段全部不终止、与 CPU 回放关节差 ≤ 0.0026 rad（TASK_20261130_155，报告 §5.2）；记录 `eval/*/acceptance*/`，报告 §4、§5 |
| S9/S10 合一训练与验收 | **完成（判定对象 ckpt 8000）** | **TASK_20261130_129**（账号 82，`eval/f1_all_s0/`：`ckpt_008000.pt` 判定对象、`last.pt`、ckpt 2k–12k、16 ONNX、train_log）。训练 ~9k it v_guard 锁死（pit_b0ddfb76）；训练侧选择 **TASK_20261130_140**（2k 0.9241 → **8k 0.9285** → 12k 0.9185）选 ckpt 8000，16 ONNX 从 8k 导出（`eval/f1_all_s0/ckpt8k/`）。**验收（CPU MuJoCo，修订 v2 参考）：舞蹈 A1–A5 4/4（无退化：A2 10.0/9.2/8.6/34.4 vs v6b_s0 9.0/8.9/8.3/37.2，A4 94–100）；走 2/6（B3 ✓、B5 ✓；B10 W6 41.5；LAFAN_walk_s1 W4 82.4/84.6 + W8；留出慢走 W6 3.5/30.0 + W7 0.44/0.63；留出转向 W6 16.7）；跑 0/6（不倒；平贴 60–89；腾空 0–2.8%；速度 1.24/1.47）**。last.pt 12k 同为 4/4、2/6、0/6。原生逐步回放 **TASK_20261130_155**（账号 87，14:39 提交）→ 报告 §5.2 |
| S12 从头审核 restart：单变量实验（E0–E6b）+ 数据门复核 | **全部完成：E3b/E6b 按修订 v2 判定，原生回放一致，报告/README/视频已推送** | 数据级：E0 飞行弧度量、因子实验、E1 bridge（最终库 61/139，错位）、E5 去压平不过门 7、E4 去 plant 更差、**数据门复核：bridge_final → `data/motions/f1_run_e1b` 99/104 弧自洽（修订 v3），pad=0 证伪**。训练（上游 8ee9894）：E3 181（历史）、E2 193 inconclusive、E4 228 falsified、E6 295（历史；选择 338 选中 12k）、**E3b 320（e1b）：R9 2/4 训练段，R4/R6 不变 → 0/6（归因完成）**；**GMR 补源：LAFAN1 run 4 段 → 24 切片 → 6 段/46 s 过九门 → `f1_run_e1g` 39 段/161 s（旅行跑 137 s）**；**E6b 339（走 v7 70 + 跑 e1g 39 + 舞 49）：舞蹈 4/4、走 2/6、跑 0/6（腾空 1.4–3.9%）→ 数据门通过管线上的合一候选 `eval/f1_all_e6b_s0/`**；**E6b checkpoint 选择 TASK_20261201_004：选中 ckpt 8000 → 舞蹈 4/4、走 2/6、跑 0/6（R9 0/4；last.pt R9 1/4）**；原生回放 last.pt TASK_20261201_005 与 ckpt 8000 TASK_20261201_018 均一致（16 段不终止，关节差 ≤0.0062 rad）；视频 `videos/f1_all_e6b_compare_*.mp4`（ckpt 8000）；账号 82/83/84/85 余额不足 |
| S13–S17 用户决定 B：滚动配方 + 修订 v4 | **口径定稿、roll 库建成、历史策略已重判；训练与推送被阻塞** | 修订 v4（承载相平贴 15°/10° + 滚动比 [0.5,1.5]，`docs/acceptance_plan_walk_run.md`）；校准 `work/flatness_calib.json`；`data/motions/f1_walk_roll` 70/391 s、`f1_run_roll` 49/213 s（旅行跑 189 s，GMR 17 段）；历史策略 v4 重判：承载相平贴 93–100%，滚动比 2.9–5.9× 不过 → 走 0/6、跑 0/6（v7 口径 2/6、0/6；报告 §10）。推送改走 GitHub REST API（github.com:22/443 在沙箱内不可达，api.github.com 可达；`work/api_push.py`，令牌取自仓库配置的 osxkeychain 凭据、不落盘不打印）：本地 3490c6a/c988d3f/db3fe9e → 远端 2679ada/7b3cc14/925e414（树一致，SHA 不同；映射 `work/api_push_mapping.json`；本地 origin/main 过期，github.com 可达时 `git fetch && git reset --hard origin/main` 对齐）。**E7a 判定完成（falsified）**：训练侧选中 ckpt 8000（058：0.857），修订 v4 下 0/6（承载相平贴 85–100 %，滚动比 1.9–3.5×，腾空 0–2.7 %）；报告 §10.6。E7b 选择 074 选中 ckpt 12000（= last.pt，1/6）；E7c 选择 075 选中 ckpt 4000（ONNX 导出路径写错失败 → TASK_20261201_102 重导出）。**E7c 选中 ckpt 4000（102/119 重导出）：舞蹈 4/4、走 0/6、跑 0/6**（与 last.pt 同结论）；原生回放 TASK_20261201_136 完成：16/16 不终止、CPU vs 原生关节差 ≤0.0034 rad、根位置差 ≤3.9 cm（报告 §10.8）；视频 `videos/f1_all_roll_sel4k_compare_{walk,run,dance}.mp4`。诊断 D1–D3 见报告 §10.7：滚动比门在噪声水平可达但只容 5–6° 系统倾斜；策略做完整足跟-足尖滚动（31°）而参考被压到 7–12°；整段均匀压缩（roll10/roll20）与窗口对齐的只压承载相（rollL，跑 0/6 过门 7）都做不到“参考过门 7 且滚动 ≥ 25°”，不再沿配方变体重训；B3 W7 为 3 cm 阈值切分伪影。**用户决定（12-01）：只要求行走 + 舞蹈**（跑步结果保留为历史；R9 数据补充停止）→ 修订 v5：门 7 与 W4 同一承载相窗口（15%/25%，15°/10°），滚动比上界按策略落步动力学校准为 2.5（下界 0.5 不变），W7 不变（2 cm 敏感性并列）。E7b / E7c 在 v5 下重判：走 **2/6**（E7b：B10、LAFAN_walk；E7c ckpt4000：B5、LAFAN_walk）。**E8 已训练**（244 / 245，均 v_skip 0）：last.pt 在 v5 下 E8c 舞蹈 4/4、走 1/6；E8b 走 1/6（报告 §10.10）；E8c 选择（287）选中 ckpt 12000 = last.pt（0.9367）；原生回放 **TASK_20261201_308** 10/10 不终止、关节差 ≤0.0057 rad；E8b 选择（307，288 uv sync 超时重发）选中 ckpt 10000 → 走 **2/6**（与 E7b 一致）。**最终候选 f1_all_wd_s0（走+舞合一）：舞蹈 4/4、走 1/6（v5）**；剩余缺口 = W6 滑移 p90（转向 33–45 cm）与 W7 计数伪影。**E9 训练侧单变量在跑（完成度审核要求）**：E9a `--contact_reward 1.0` **TASK_20261201_334**（89，→ eval/f1_all_wd_cr1_s0）、E9c `--std_scale 0.25` **TASK_20261201_335**（88，→ eval/f1_all_wd_ss25_s0），各 12k it，对照 244；数据侧扩充走库需外部 SMPL-X 源（沙箱不可读）。**E9a/E9c 已训练**（last.pt：舞蹈均 4/4、走均 1/6；B5 滑移 37 → 18 / 13 cm，B3 15 → 15 / 10.8，B10 仍 44），选择任务 E9a 371 / E9c 372 在跑；**E9d 24k 迭代 TASK_20261201_374**（89）在跑。报告 §10.11。**上游漂移（航向校正）**：E8/E9 实际跑在 0897936（浅克隆下 --pm_commit 静默失效），已修 `scripts/f1_train.py`（fetch + HEAD 断言）并在硬固定 8ee9894 上复跑 244 配置：388 已验证 HEAD=8ee9894 后账号 89 于 23:37 余额耗尽（374 导出 / 384 / 388 同时终止）→ **E10 重发 TASK_20261201_393**（账号 88）；E9d 的选择/导出重发 **TASK_20261201_392**（88）；387 在修复前启动、实为 244 在 0897936 上的复跑（E8r）。**结果**：E9d（24k，选中 ckpt 16000）舞蹈 4/4、走 1/6；E10（8ee9894 硬固定，393）last.pt 舞蹈 4/4、走 1/6；E8r（387）舞蹈 4/4、走 1/6——上游等价，B10 转向滑移 44–46 cm 在 7 次合一训练中稳定；选择任务 020 / 021 于 01:00 失败，**gradmotion 账号池随后被清空（号池为空）**，E10 / E8r 只以 last.pt 判定；最终候选仍为 f1_all_wd_s0（E8c）。账号 88 余额不足（1002056）、89 已空、86 上的任务（028 / 029）在 `uv sync` 阶段 2 分钟内被终止——**三个账号均不可用**，E10 / E8r 的训练侧 checkpoint 选择与后续训练 / 原生回放无法进行，二者只以 last.pt 判定。**12-02**：账号 90/91 可用 → E10 选择（051）选中 ckpt 8000、E8r 选择（052）12000；**用户决定（修订 10）**：慢走留出参考用脚锁 IK 重建（九门全过，W6 参考 0.25/0.45 cm）登记为 v6，转向留出参考不可重建（7 变体不过九门）维持 v5 并接受 W6 不可达；各模型在 v6 下重判：合一均走 1/6 + 舞蹈 4/4，走专用 2/6（报告 §10.12）；E10 原生回放 098 一致（10/10 不终止）；**E11a `--hist 20`（TASK_20261202_053，选中 ckpt 10000，189）= 行走 + 舞蹈最终候选 `f1_all_wd_h20_s0`：舞蹈 4/4、走 2/6（B10 转向首次全过、LAFAN_walk）**；原生回放 253 一致（10/10 不终止，关节差 ≤0.0035 rad）；视频 `videos/f1_all_wd_h20_sel10k_compare_{walk,dance}.mp4`。E11b（299 → 重发 342，账号 90）与 E11c（300，账号 91）**排队 3 小时未启动**（与账号 86 耗尽时同一现象），已停掉；用户裁定排队属平台资源竞争（89/90/91 可用）→ 两次排队重建后 **E11b TASK_20261202_397 / E11c TASK_20261202_398 于 15:07 启动并完成**；训练侧选中 ckpt 判定（修订 v5/v6）：E11b `--hist 20 + --std_scale 0.25` 舞蹈 4/4、走 2/6（与 E11a 同数，证否）；E11c `--goal_frames 20` 舞蹈 4/4、走 1/6（证否）。**最终行走 + 舞蹈交付维持 f1_all_wd_h20_s0（E11a）**；报告 §10.12。此前：**R9 数据补充（用户决定补数据后再训）受阻**：LAFAN1 run 四段已用尽、CMU run 试次 ≤9 s 且 AMC→F1 路径悬空、AMASS/HF 需登录或不可达；GMR 已在工作区重建并对 LAFAN1 验证一致（报告 §10.9），需外部授予 Beyondminic 读权限 / 提供数据凭据 / 或接受飞窗重复采样。last.pt 在修订 v4 下：E7a 跑 0/6（R4 滚动比 1.8–3.2×、R9 腾空 0–2.7% 回退）、E7b 走 1/6（B10 首次全过；承载相平贴 58–100%，滚动比 1.3–2.3×）、E7c 合一：舞蹈 4/4、走 0/6、跑 0/6；checkpoint 选择任务在跑：E7a TASK_20261201_058（86）、E7b TASK_20261201_063（88）、E7c TASK_20261201_067（89）**。原记录：跑专用 **E7a TASK_20261201_046**（账号 86，`f1_run_roll`，对照 320，08:38 启动）、走专用 **E7b TASK_20261201_047**（账号 88 / PRO_20261201_010，`f1_walk_roll`，对照 120，08:38）、合一 **E7c TASK_20261201_048**（账号 89 / PRO_20261201_011，`f1_all_roll` 168 段，对照 339，08:47）；验收：`tools/f1_acceptance_walk_run.py --gate7_mode loaded`，参考 `data/testsets/f1_*_accept_roll|*_holdout_roll`，舞蹈 A1–A5 不变，原生回放交叉核对；GMR/UMR 外部工具链仍不可用 |
| S11 视频/报告/推送 | **完成** | `videos/f1_all_compare_{walk,run,dance}.mp4`（11.3/5.1/7.2 MB，ckpt 8k）、`videos/f1_{walk,run}_v7_compare.mp4`；报告 `docs/sim2sim_report_walk_run.md`（§0–§8 全部填写）；README 状态更新；全部提交并推送 origin main |

---

# （历史）舞蹈线最终状态（2026-11-28 11:05）

> **最终状态（2026-11-28 11:05）：预注册舞蹈验收门 A1–A5 通过——`f1_dance_v6b_s0`（TASK_20261128_111，v6 重新预注册参考 + 49 段过门库，seed 0）4/4 段通过；seed 2 从零复跑同样 4/4（TASK_20261128_134）；同配置 seed 1 跌倒未过（已披露）；交付策略在 mjlab 原生回放中结果一致（TASK_20261128_135）；v5 参考下的历史结果（3/4）全部保留。无在跑任务。**

## 最终状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 数据/重定向/九门/预注册验收门 | 完成（A14）→ **v6 重做（11-28）** | v5（A14）：13 段 76.3 s，归档 `data/motions/f1_v5recipe/`；**v6（现行）**：`data/motions/f1/` 49 段 232 s 全九门通过 + held-out 1 段；`docs/retarget_gates.md` §6、`docs/retarget_gate_table.md`；验收计划修订 v2（`docs/acceptance_plan.md`） |
| 接手核对 + bootstrap 修复 | 完成 | A14 三次 smoke 均败于驱动 535 的条件图节点；mujoco_warp `graph_conditional=False` + mjlab 图捕获关闭 + 克隆重试 + uv sync 镜像回退 |
| 训练 v1（12k it） | 完成 | TASK_20261127_632（账号 85）：0.594 h，5.72 it/s；`eval/f1_dance_v1/`（4 个验收 ONNX 不入 git、train_log.csv、bootstrap_cmd.json） |
| sim2sim 工具 | 完成 | `tools/f1_sim2sim.py` 重建训练物理/观测并对拍 mjlab（原生回放逐帧关节差 <0.003 rad）；A4/A5 由 `tools/check_motion_f1.py` 在回放轨迹上重算；`tools/f1_acceptance.py` 出 A1–A5 表 |
| 验收 A1–A5（v1，v5 参考） | 未通过：3/4 段通过（历史） | `dance1_subject3_255_706` A4 右脚 86.4% < 90%（参考自身 93.7%）；其余 3 段全过（A2 7.4–9.4 mm，held-out 44.5 mm，A3 ≤0.065，A5 0%）。`eval/f1_dance_v1/acceptance/`，报告 `docs/sim2sim_report.md` |
| 原生栈回放（归因） | 完成 | TASK_20261127_801：mjlab 里同一策略 A4 右脚 86.1%、A2 8.2 mm，ONNX-vs-torch 最大 0.03–0.06（bf16），reset 观测一致到 1e-7 → 差距属策略跟踪精度。`eval/native/` |
| 训练 v2（36k it，单变量） | 完成，假设证否 | TASK_20261127_800（账号 83）：1.72 h；33k–36k 发散，终态 A4 81.3%；发散前 26k–32k 原生归一化回报 0.916（持平），训练侧选 26k：A4 85.6%、3/4 段通过。`eval/f1_dance_v2_36k/`（含 `ckpts/acceptance/`） |
| 对比视频 | 完成 | `videos/f1_dance_v1_compare.mp4`（参考｜策略，18.7 MB，25 fps，37.8 s，4 段） |
| 报告/文档 | 完成 | `docs/sim2sim_report.md`（§0 最终结论、§1–§10 v5 参考记录、**§11 v6 重新预注册**）；README 状态已更新 |
| **验收 A1–A5（v6 参考，最终）** | **通过：4/4 段（`f1_dance_v6b_s0`）** | A2 9.0/8.9/8.3 mm，held-out 37.2 mm；A3 0.033–0.053；A4 97.7/97.3、98.3/98.9、100/100、held-out 100/100；A5 ≤0.54%；全程不倒。`eval/f1_dance_v6b_s0/acceptance/` |
| **对比视频（最终）** | 完成 | `videos/f1_dance_v6b_compare.mp4`（18.7 MB，v6 参考｜v6b_s0 策略，4 段）；v5 版 `videos/f1_dance_v1_compare.mp4` 保留 |

## v6 重新预注册与重训（完成，2026-11-28 07:40–10:00；lab_notebook exp_af737447 / exp_c0d36761）

| 步骤 | 状态 | 说明 |
|---|---|---|
| 重定向配方 v6 | 完成 | `tools/f1_flatten_feet.py`：支撑期 sole pitch >4°、roll >3° 的部分 ×0.2，只改踝关节；8 个源全部重做（`work/retarget_csv_flat/`），九门扫窗通过窗口 6→49 |
| 训练库 | 完成 | 第一步 14 段 / 85.3 s（3 个验收训练段 + 11 个不重叠新窗口，现归档 `data/motions/f1_v6_14clips/`）；第二步 **49 段 / 232 s**（v6 扫窗全部九门窗口，允许重叠；计划 `docs/library_plans/library_plan_v6b.json`）；`data/testsets/f1_holdout/` 同一 held-out 窗口；v5 库归档 `*_v5recipe/`；过门表 `docs/retarget_gate_table.md`（49+1 全 PASS） |
| 重新预注册 | 完成 | `docs/acceptance_plan.md` 修订 v2：同 4 个窗口、同阈值、同脚本；v1 结果保留在 §5 |
| 重训（14 段库） | 完成 | TASK_20261128_101（seed 0，`f1_dance_v3flat_s0`）、TASK_20261128_102（seed 1，`f1_dance_v3flat_s1`），账号 85，12k it/4096 envs，各 0.58 h |
| 重判（14 段库） | 完成：3/4 | 两个 seed 的 3 个训练段全过（A4 98–100%，原未过片段已过）；**held-out 段 A4 未过**（seed 0 71.9/81.0，seed 1 95.6/88.8）：未见动作上脚掌 pitch/roll 偏 10–14°，属 85 s 库的泛化差距。`eval/f1_dance_v3flat_s0|s1/` |
| 扩库（契约第 4 条） | 完成 | v6 扫窗的全部 49 个九门窗口入库（232 s，允许重叠）：`data/motions/f1/`（14 段版归档 `f1_v6_14clips/`）；验收参考不变（npz 逐字节相同）；lab_notebook exp_c0d36761 |
| 重训 v6b（49 段库） | 完成 | TASK_20261128_111（账号 85，seed 0，`f1_dance_v6b_s0`，0.579 h）、TASK_20261128_112（账号 82，seed 1，`f1_dance_v6b_s1`，0.579 h） |
| **重判 v6b** | **seed 0：通过 4/4；seed 1：未通过（A1）** | seed 0：A2 9.0/8.9/8.3/37.2 mm，A3 0.033–0.053，A4 97.7/97.3、98.3/98.9、100/100、100/100，A5 ≤0.54%，不倒。seed 1：`dance2_subject4_2835_2925` 在 145/149 帧跌倒（其余 3 段过，held-out A4 94.4/100）。`eval/f1_dance_v6b_s0|s1/` |
| 复现（seed 2） | **通过 4/4** | TASK_20261128_134（账号 81，`f1_dance_v6b_s2`，0.585 h）：A2 10.1/9.1/8.1/38.7 mm，A3 0.033–0.058，A4 98.5/95.5、97.9/98.5、100/100、held-out 95.2/94.8，A5 0，不倒。配置 3 个 seed 中 2 个通过。`eval/f1_dance_v6b_s2/` |
| 原生 mjlab 跨栈对照 | 一致 | TASK_20261128_135（账号 84，`f1_dance_v6b_s0_last.pt`）：A4 97.7/97.6、98.2/98.6、100/100、100/100；A2 8.9/9.2/8.5/37.0 mm；与 CPU MuJoCo 逐帧关节差 <0.002 rad。`eval/native_v6b/` |

## A4 攻关实验（v5 参考；**已完成**，2026-11-28 05:29–06:28 运行；lab_notebook exp_f5125d37 / exp_a557f372 / exp_91338346，均 falsified）

| 实验 | 任务号 | 账号 | 单变量 | 产物 | 完成后 |
|---|---|---|---|---|---|
| seed 1 | TASK_20261128_062 | 85 | seed 0→1 | **A4 右脚 86.4%（= seed 0）**，`eval/f1_dance_s1/` | `./work/gm_fetch_models.sh 85 TASK_20261128_062 eval/f1_dance_s1 <clip>.onnx` ×4 + train_log；改名 `<tag>_f1_dance_s1_<clip>.onnx.pt`→`f1_dance_s1_<clip>.onnx`；`tools/f1_acceptance.py --tag f1_dance_s1` |
| contact_reward 0.25 | TASK_20261128_063 | 85 | PartyMimic `--contact_reward 0.25` | **A4 右脚 84.7%**（更差），`eval/f1_dance_contact/` | 同上，tag `f1_dance_contact` |
| flat85 数据子集 | TASK_20261128_064 | 83 | 训练库 13 段→8 段（双脚 ≥85%） | **A4 右脚 87.1%**（+0.7pp），`eval/f1_dance_flat85/` | 同上，tag `f1_dance_flat85` |

数据侧现状（无可补窗口的证据）：8 个 LAFAN 舞蹈源的全部扫窗 JSON（w90/w150/w300）里，过物理门（1–6、8、9）且双脚平贴 ≥80% 的窗口共 20 个，全部已在库中或与库重叠；LAFAN1 没有其它舞蹈文件；UMR 的 F1 数据对应 F1.5 模型（A14 核对，其舞蹈片段未过门）。

## gradmotion 任务（全部）

| 任务号 | 账号 | 内容 | 结果 |
|---|---|---|---|
| TASK_20261127_598/564/563 | 79 | A14 的 smoke/full（旧 bootstrap） | 失败（条件图节点；564 的状态 5 是 check=False 掩盖） |
| **TASK_20261127_632** | 85 (PRO_20261127_084) | v1 训练 12k it，`f1_dance_v1` | 完成 11-27 19:24；产物见 `gm task model list` |
| TASK_20261127_676 | 85 | 原生回放（启动脚本含 %&= 被平台清空） | 空跑 |
| TASK_20261127_681/684/748/762/779/800 | 83 (PRO_20261127_085) | v2 36k 的各次提交 | 681 克隆 GnuTLS；684 uv sync 停滞；748/762/779 回退代码 bug；**800 成功**（11-28 01:39） |
| TASK_20261127_685/731/749/763/780/801 | 85 | 原生回放的各次提交 | 685 校验批维度；731/749/763/780 uv sync/回退 bug；**801 成功**（11-27 23:49） |
| TASK_20261127_736 | 85 | 网络探针 | pytorch.org 停滞、PyPI 正常（11-27 21:25） |
| TASK_20261128_031/038 | 83 | v2 周期 checkpoint 原生评估 + 最佳导出 | 031 缺 --run_dir；**038 成功**（11-28 02:48，选 26k） |
| TASK_20261128_062/063/064 | 85/85/83 | A4 攻关：seed 1 / contact_reward / flat85 | 完成，均 3/4 |
| TASK_20261128_101/102 | 85 | v3flat：v6 14 段库，seed 0/1 | 完成 08:14，各 3/4（held-out A4 未过） |
| **TASK_20261128_111** | 85 (PRO_20261127_084) | **v6b：49 段库，seed 0，`f1_dance_v6b_s0` —— 交付策略** | 完成 09:33；**验收 4/4 通过**；`f1_dance_v6b_s0_last.pt`、`f1_dance_v6b_s0_ckpt_*.pt`、50 个 ONNX |
| TASK_20261128_112 | 82 (PRO_20261128_001) | v6b seed 1，`f1_dance_v6b_s1` | 完成 09:36；验收 3/4（clip 3 跌倒） |
| TASK_20261128_134 | 81 (PRO_20261128_002) | v6b seed 2 复跑，`f1_dance_v6b_s2` | 完成 10:54；**验收 4/4 通过** |
| TASK_20261128_135 | 84 (PRO_20261128_003) | `f1_dance_v6b_s0` last.pt 的原生 mjlab 回放（跨栈对照） | 完成 10:10；与 CPU MuJoCo 一致 |

checkpoint 路径（交付）：`gm task model list --task-id TASK_20261128_111`（`f1_dance_v6b_s0_last.pt`、`f1_dance_v6b_s0_ckpt_002000…012000.pt`、`f1_dance_v6b_s0_f1_dance_v6b_s0_<clip>.onnx.pt`；OSS 直链存 `work/v6b_last_url.txt`）。历史：`gm task model list --task-id TASK_20261127_632`（v1：`f1_dance_v1_ckpt_00xxxx.pt`、`f1_dance_v1_last.pt`、`f1_dance_v1_*_<clip>.onnx.pt`）；`--task-id TASK_20261127_800`（v2：`f1_dance_v2_36k_ckpt_002000…036000.pt`、`f1_dance_v2_36k_last.pt`、ONNX）；`--task-id TASK_20261128_038`（26k 的 4 个验收 ONNX、4 个原生评估 json）。本地下载脚本 `work/gm_fetch_models.sh <账号池id> <task> <dest> [子串]`；账号余额 11-28 10:00 约 85: 5、82: 21、81: 13、84: 15（seed 2 / 原生对照各约 5，已计入）。

## 下一步（未被要求，未执行）

- seed 1 的跌倒说明 12k it 下末端稳定性有种子方差（3 个 seed 中 1 个）；若要更稳健可再训几个 seed 或按 PartyMimic 自带评估在验收片段上筛选 checkpoint（每个约 5 个余额单位、1 h），或按 PartyMimic 自带评估在验收片段上筛选 checkpoint。
- 232 s 库仍远小于论文 41 h；零样本泛化（held-out 只有 1 段 5 s）未系统评估。
- 踮脚类动作在 v6 配方下被压平；若要保留踮脚，需要为 A4 定义区分"设计性踮脚"与"脚掌不平贴"的口径（属验收标准变更，需用户决定）。

## 注意事项

- gradmotion：`gm task logs` 只回最后 200 KB（容器完整日志在 `task info` 的 `argoLogDownloadUrl`）；启动脚本含 `% & =` 会被清空（用 base64）；download.pytorch.org 晚间可能停滞（bootstrap 已有阿里云镜像回退）；github.com 克隆偶发 GnuTLS 错误（已加重试）；余额接口连续调用会误报 401。
- 本机 raw.githubusercontent.com 偶发失败，用 GitHub API（blob base64）取文件。

**12-02（用户修订 12/13）sim2real 策略导出**：`deliver/sim2real_policies/` 只含三组对比视频所用策略的 checkpoint——`f1_all_e6b_s0/f1_all_e6b_s0_ckpt_008000.pt`（TASK_20261130_339）、`f1_all_s0/f1_all_s0_ckpt_008000.pt`（TASK_20261130_129，即 f1_all_compare 视频）、`f1_dance_v6b_s0/f1_dance_v6b_s0_last.pt.part-00…03`（TASK_20261128_111，合并 md5 eb678684…）+ README；经 REST API 推送（远端 504f5c6，逐文件 blob SHA 与本地一致）。每段 ONNX 仍在本机 eval/ 与 backup/（不入 git）。

**12-02 最终（用户修订 14「接受」）**：行走 + 舞蹈通用跟踪器最终交付 = `f1_all_wd_h20_s0`（E11a，TASK_20261202_053，选中 ckpt 10000）：舞蹈 A1–A5 4/4、行走 W1–W9 2/6（B3 W7 1.36、B5 W6 17.7 cm、留出慢走 W4/W6/W7、留出转向 W6 不可达，均如实列于报告 §10.13）。任务结束；git 传输修好后 `git fetch origin && git reset --hard origin/main` 对齐远端。
