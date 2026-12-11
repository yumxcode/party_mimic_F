# F1 29DOF PartyMimic 跳舞 — 训练与 MuJoCo sim2sim 验收报告

日期：2026-11-27（v1）／2026-11-28（v6 重新预注册，§11）· 任务：A14 续跑 · 判定依据：`docs/acceptance_plan.md`（训练前预注册，阈值全程未改；修订 v2 只换参考动作）

## 0. 结论（先看这里）

**最终（2026-11-28，v6 重新预注册参考，§11）：舞蹈验收门 A1–A5 通过。** `f1_dance_v6b_s0`（TASK_20261128_111，49 段过门库 232 s，12k it，seed 0）在 4 段预注册片段上 **4/4 通过**：A1 全程不倒；A2 9.0 / 8.9 / 8.3 mm（训练段，限 50）、**held-out 37.2 mm（限 80）**；A3 0.033–0.053 rad（限 0.20）；**A4 双脚平贴率 97.7/97.3、98.3/98.9、100/100、held-out 100/100（限 90）**；A5 ≤ 0.54%（限 3）。详见 §11.3，视频 `videos/f1_dance_v6b_compare.mp4`（18.7 MB）。

必须一起读的三点：(1) 通过所依据的参考动作是**用户授权**（选项 b）后用 v6 配方压平脚掌的重定向结果，不是 v5 原始重定向——在 v5 参考下同一套门**仍是 3/4 未过**（下表，§3–§10）；(2) 同配置 **3 个 seed 中 2 个通过**（seed 0、seed 2 从零独立训练均 4/4；seed 1 在 3 s 片段末 4 帧跌倒，A1），交付策略为 seed 0；交付策略在 PartyMimic 原生仿真器（mjlab）里回放得到同样的通过结果（§11.4）；(3) 库由 14 段 85 s 扩到 49 段 232 s 才让 held-out 段过 A4（§11.2）。

以下为 v5 参考（原始重定向）下的记录，全部保留：

| 项 | 结果 |
|---|---|
| PartyMimic 训练（gradmotion，F1 29DOF，项目 kp/kd） | **跑通**：TASK_20261127_632，12000 it / 4096 envs，0.594 h（5.72 it/s），`sim_r` 0.86，训练期终止率 0 |
| 策略导出 + CPU MuJoCo sim2sim | **跑通**：14 个 ONNX（每段一个），`tools/f1_sim2sim.py` 重建训练物理与观测后回放 |
| 舞蹈验收门 A1–A5（4 段） | **未通过（3/4 段通过）**：`dance1_subject3_255_706` 的 **A4 右脚平贴率 86.4% < 90%**（参考自身 93.7%）；其余 3 段（含 held-out）A1–A5 全过。A1 4/4 不倒，A2 7.4–9.4 mm（限 50）/ held-out 44.5 mm（限 80），A3 0.031–0.065 rad（限 0.20），A5 0% |
| 加迭代（v2：36000 it，§8–9） | **不改变结论**：终态 33k 后发散（A4 81.3%）；发散前的最佳 checkpoint（26k，训练侧选择）A4 右脚 85.6%、A2 8.4 mm，与 v1 逐项相同 |
| 种子 / 接触奖励 / 数据侧（§10） | **均不改变结论**：seed 1 → 86.4%（与 seed 0 相同）；`--contact_reward 0.25` → 84.7%；只留双脚 ≥85% 的 8 段训练 → 87.1%。现有 8 个 LAFAN 舞蹈源中没有可补的合格窗口（20 个全已入库）；再压平脚掌只能改验收片段的参考，未做 |
| 对比视频 | `videos/f1_dance_v1_compare.mp4`（参考｜策略，18.7 MB，25 fps，37.8 s，4 段；v5 参考） |
| **v6 重新预注册后（§11）** | **通过（4/4）**：v6b seed 0 四段 A1–A5 全过，A4 97.7–100%，held-out 100/100；seed 1 在 3 s 段末跌倒（A1）未过 |

A4 差距的性质：该段参考本身右脚平贴率只有 93.7%（脚掌 pitch p95 10.5°，门限 10°），策略回放的脚掌 pitch 比参考系统性高约 3°（p95 13.0°），把 57 个"参考 ≤10° 但回放 >10°"的帧推过门限。属策略在脚掌姿态上的跟踪精度（A3 整体关节误差 0.031 rad），不是跌倒或数据缺陷。PartyMimic 原生仿真器（mjlab）里的同一策略回放给出同样的结果（右脚 86.1%，A2 8.2 mm，与 CPU MuJoCo 轨迹逐帧关节差 <0.003 rad），排除了 sim2sim 工具/导出/物理栈差异；详见 §4、§6。

## 1. 训练

| 项 | 值 |
|---|---|
| 平台 | gradmotion，账号池 id=85，项目 PRO_20261127_084，镜像 BJX00000396 / V000452，1× RTX 4090 24 GB（驱动 535.183.01，CUDA 12.2） |
| 任务 | **TASK_20261127_632** `pm-f1-dance-v1`，18:28 启动，19:24 结束（状态 5） |
| 启动脚本 | `gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --tag f1_dance_v1`（bootstrap 提交 7338c64） |
| 算法/代码 | PartyMimic `main@0c17a63`（uv.lock：torch 2.9.0+cu128、mjlab 1.6.0、mujoco-warp 3.11.0、warp 1.16.0）+ 本仓库 `src/partymimic/f1`、`assets/f1`、`data/motions/f1` |
| 配置 | PartyMimic 默认配方（MLP 编码器、joint 接口、`--pi_ref_skip`、`--wm_guard 5 --v_guard 5`），seed 0，12000 迭代，4096 环境，`--ckpt_minutes 20`；完整命令见 `eval/f1_dance_v1/bootstrap_cmd.json` |
| kp/kd | `src/partymimic/f1/f1_constants.py`：下肢取自项目《F1 下肢 kp_kd 选取.html》（hip 70/9.5、70/9.0、90/4.2，knee 90/6.9，ankle 60/4.6、45/2.4），**上肢取自 Beyondminic-Weilai-X1/F1_29DOF/f1_kp_kd.json 的 `upper_x1_planB`**（lumbar 90/8、70/8、100/8，shoulder 40/4、40/4、40/2，elbow 30/1.9、20/1.0，wrist 15/1.0、15/1.0）；armature 腿 0.0638/0.196/0.068、上肢 0.01 |
| 训练曲线 | `eval/f1_dance_v1/train_log.csv`：1000 it 后基本平台（sim_r 0.844→0.869@2k→0.86@12k，wm_err8 0.124→0.09→0.082），term_frac 0 |
| 产物 | `f1_dance_v1_ckpt_002000…012000.pt`、`f1_dance_v1_last.pt`（132 MB）、14 个 `…_<clip>.onnx.pt`（各 37 MB）、`train_log.csv`；`gm task model list --task-id TASK_20261127_632`。本仓库留存 4 段验收 ONNX 于 `eval/f1_dance_v1/`（不入 git） |

### 1.1 A14 失败根因与修复（为什么此前训练从未跑通）

A14 的三次 smoke（TASK_563/564/598）全部败于 `RuntimeError: Conditional graph nodes require CUDA driver 12.4+`（564 的"状态 5"是 `check=False` 掩盖的失败）。根因：gradmotion 4090D 主机的驱动为 535（CUDA 12.2），而 MuJoCo-Warp 3.11 的求解器把 Newton 迭代循环实现为条件图节点（`wp.capture_while`），mjlab 自带的图捕获和 PartyMimic `train.py` 自己的采集图捕获都会撞上它。修复（`scripts/f1_train.py`）：

1. mjlab `sim.py` 的 `_GRAPH_CAPTURE_MIN_DRIVER = (12, 4)` → `(99, 0)`：mjlab 自身不再捕获，`step()` 直接调 `mjwarp.step`（A14 已做，保留）。
2. mujoco_warp `io.py` 的 `opt.graph_conditional = True` → `False`：这是 mujoco_warp 自己的驱动检查给出的建议（"conditional graph nodes are not available for < 12.4 — Model.opt.graph_conditional should be set to False"），求解器改为固定 100 次迭代的普通循环（已收敛世界早退，物理等价），PartyMimic 的采集图就能把它当普通节点捕获。
3. 兜底：`PM_F1_EAGER_COLLECT=1` 让采集步保持 eager（`tools/patch_partymimic.py` 的开关），smoke 若再败于条件图节点则自动回退。本次 **未触发**：日志 `cuda_graph: captured one collection step in 0.2 s`，`eager_collect=False`。

其它 bootstrap 改动：checkpoint 看护线程每 60 s 把新 `.pt` 发布到 `/workspace/output`；训练日志、ONNX 以 `.pt` 后缀随产物上传；补上 held-out 片段的拷贝（A14 的导出循环因目录未拷贝而为空）；`[boot]` 摘要在结束前重打（gradmotion 日志只留最后 200 KB）。

## 2. MuJoCo sim2sim（`tools/f1_sim2sim.py`）

A14 留下的脚本未跑过，经逐项对拍 PartyMimic / mjlab 源码后发现并修正了以下与训练不一致之处（修正前的回放结果保留在 `eval/f1_dance_v1/acceptance_toolbug_6d/`，策略在 0.3–0.6 s 内倾倒，是工具错误而非策略表现）：

| 项 | A14 版本 | 现在（对拍依据） |
|---|---|---|
| 地面 | 无 | mjlab `TerrainEntityCfg(plane)` 的平面几何（默认接触参数） |
| 脚底球碰撞组 | 原始 2/4、4/2（脚与脚相撞、与地不撞） | 实体 `get_spec()`：contype=0 conaffinity=1 |
| 执行器 | `forcerange ±1e6`，armature=0 | 按 mjlab `BuiltinPositionActuatorCfg` 编译结果：gainprm=kp，biasprm=(0,−kp,−kd)，不限 ctrl，forcerange=±effort_limit，armature=0.0638/0.196/0.068/0.01；kp/kd/默认位姿/action_scale/tracked bodies 与 ONNX 元数据逐项断言一致 |
| 物理参数 | 部分 | PartyMimic `make_sim` → mjlab `MujocoCfg`：dt 0.005，implicitfast，pyramidal，Newton 100/50，tol 1e-6，ls_tol 0.01，ccd 35 |
| 观测 | 对 body 系 qvel 左乘 Rᵀ；投影重力取列 | `MDP.obs`/`env.state()`：根角速度 = qvel[3:6]（根系），投影重力 = −R[2,:] = Rᵀ(0,0,−1)，6D 相对姿态 = `RᵀR_ref` 前两列按行展开（`R[:, :2].reshape(6)`） |
| 帧对齐 | 回放后一帧 vs 参考当前帧 | 与 `evaluate.py` 一致：帧 f 的机器人状态在步进前记录，对比参考 f |
| 动作时序 | 用上一帧历史算动作 | 先追加帧 f 的观测再算帧 f 的动作；`action_at` 内断言历史末项等于当前观测（stale history 直接报错） |

自检：`--oracle_npz`（纯 PD 跟参考）与 `--kinematic`（逐帧置为参考）两种模式；kinematic 整段回放 A2=4e-8 m、A3=0，A4/A5 与参考门数值一致（dance1_subject3：97.2/93.7，0%）。注意 F1 的踝 kp 60/45 远小于 ~216 N·m/rad 的倾覆刚度，纯 PD 连默认站姿都保持不住（`f1_kp_kd.json` 的 `pd_free_stand` 记载），所以 oracle 在 1–2 s 内倾倒属预期，不是上界。

A4/A5 的计算：回放轨迹写成 PartyMimic 格式的 `<clip>_motion.npz`（50 Hz），用九门工具 `tools/check_motion_f1.py` 的 gate 7/9 公式重算；支撑期 = 触地连续 ≥ **8 帧@50 Hz**（等价于九门的 5 帧@30 fps = 0.167 s；在看到策略结果前决定），并记录支撑帧数（<10 帧判为无效）。A1 = 全程 base z > 0.25 m 且倾角 < 0.8 rad。

## 3. 验收结果（A1–A5，逐门实测值）

回放：4 段均从第 0 帧播到最后一帧，无跌倒。

| 片段 | 类型 | 帧数 | A1 跌倒 | A2 局部 body 误差 mm（限） | A3 关节误差 rad（限 0.20） | A4 平贴率 % L/R（限 90） | A5 内收 %（限 3） | 判定 |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | 训练 | 750/750 | 否（min z 0.530，max 倾角 0.55 rad） | **8.2**（50） | **0.0310** | 94.8 / **86.4 ✗** | 0.00 | ✗（A4 右脚） |
| dance2_subject1_352_795 | 训练 | 737/737 | 否（0.559，0.47） | **9.4**（50） | **0.0354** | 93.0 / 94.3 | 0.00 | ✓ |
| dance2_subject4_2835_2925 | 训练 | 149/149 | 否（0.566，0.26） | **7.4**（50） | **0.0320** | 100 / 100 | 0.00 | ✓ |
| dance2_subject3_300_450 | held-out | 249/249 | 否（0.578，0.70） | **44.5**（80） | **0.0651** | 97.6 / 100 | 0.00 | ✓ |

支撑帧数（gate 7 样本）：750/750、732/732、149/149、249/249，全部有效。A4 用检查器默认 5 帧的敏感性数值与 8 帧完全相同。参考动作本身的 A4/A5：97.2/93.7（pitch p95 8.8/10.5°）、90.2/93.3、100/100、90.5/100，内收 ≤0.95%。

统计口径：A2/A3 按计划表取全程均值（计划未写统计量），补充分位数以免均值掩盖尖峰（`acceptance/error_percentiles.json`）：A3 的 p95（逐关节逐帧）0.102 / 0.115 / 0.097 / 0.189 rad，最大 0.84 rad（dance1_subject3 某一关节的瞬时尖峰）；A2 的 p95 16.8 / 14.6 / 15.3 / 65.9 mm，最大 43.3 / 24.1 / 22.9 / 72.4 mm。

原始数据：`eval/f1_dance_v1/acceptance/acceptance.json|md`，每段 `*.json`（指标）、`*.npz`（回放）、`*_motion.npz`、`*_gates_smf{5,8}.json`。

## 4. A4 差距分析（dance1_subject3_255_706 右脚）

- 参考右脚 750 帧中 47 帧平贴率不达标（pitch > 10°）；回放 102 帧，其中 **57 帧是"参考 ≤10° 而回放 >10°"**，集中在 f=315–340、362–366 等参考 pitch 已达 9.3–9.9° 的踮脚段，回放比参考高约 3°（12.5–13.0°）。
- 对应右踝 pitch 关节：回放 − 参考 均值 +0.020 rad（1.1°），最大 0.109 rad；整体 A3 0.031 rad。即策略把脚掌姿态跟踪到了约 1–3° 的精度，但参考在该段正处在 10° 门限边缘，这一点偏差足以把平贴率从 93.7% 拉到 86.4%。
- 训练曲线在 1000–2000 迭代后已平台（§1），单纯加迭代的预期收益有限；这是该配方 + 项目 kp/kd 下脚掌姿态的跟踪精度，不是数据不足导致的泛化失败（held-out 段 A2 44.5 mm 通过）。
- 原生栈对照（§6）：mjlab 里同一策略的右脚平贴率 86.1%、右踝目标/实际偏差与 CPU MuJoCo 一致——这是该配方 + 项目 kp/kd 下策略的跟踪精度，不是工具问题。
- 作为单变量实验，另训了一个 36000 迭代的版本（v2，其它不变），见 §8。
- 未做的事：没有改动阈值、没有更换或裁剪验收片段、没有为了过门修改参考动作。

## 5. 披露

- 训练库 13 段 / 76.3 s（A14 文档写 76.4 s，为逐段取整差异），远小于 PartyMimic 论文通用配方（41 h / 10,745 段）；本项目目标是复现这批舞蹈而非零样本泛化。
- 13 段中仅 3 段九门全过（Tier A，均为验收段）；其余 10 段（Tier B）脚底平贴率未达 90%、只用于训练、不参与验收。核实 manifest 时发现 Tier B 中有两段右脚低于文档所述的 80% 下限：`dance2_subject3_2325_2475` 79.5%、`dance2_subject3_5400_5550` 76.7%（A14 文档写"flat 80–95%"）；训练按原设计使用了全部 13 段，未因此改动。
- 上肢 kp/kd 来源见 §1（项目页面只有下肢）；MJCF 惯性合计 32.22 kg 与页面页首的 35.03 kg 不一致：35.03 是页首标称整机质量，页面计算与 URDF/MJCF 均用 CAD 导出的 32.22 kg，仿真沿用 URDF 值，未改动。
- gradmotion 镜像内没有 onnxruntime，上游 `export_onnx.py` 自带的 ONNX-vs-torch 数值校验被跳过；为核实导出与跨栈一致性，另提交了 PartyMimic 原生仿真器（mjlab/MuJoCo-Warp）的回放任务 TASK_20261127_676（记录逐步 obs/goal/action 并做 ONNX-vs-torch 校验），结果见 §6。
- 账号：A14 的账号（id=79，项目 PRO_20261127_007）余额 20 且被其它任务占用，本次改用 id=85（余额 50，训练后 44.5）；训练前已查余额。

## 6. 原生栈回放（PartyMimic 自己的仿真器 mjlab/MuJoCo-Warp，跨栈对照；验收裁决仍以 §3 的 CPU MuJoCo 回放为准）

目的：把 A4 的 86.4% 归因到"工具/物理栈差异"还是"策略精度"。`scripts/f1_native_eval.py` + `tools/f1_native_replay.py`（TASK_20261127_801，bootstrap a3114d5）在训练栈里按 `evaluate.py` 的方式从第 0 帧回放 4 段，逐步记录 obs 历史、goal、动作、状态；`tools/f1_native_compare.py` 把记录与本地 ONNX、CPU MuJoCo 回放逐项对比。

判读规则（读结果前写下）与结果：

| 规则 | 结果 | 结论 |
|---|---|---|
| (a) ONNX 在真实观测历史上的动作 vs torch 策略动作（最大绝对差） | 0.032 / 0.022 / 0.055 / 0.025（均值 ≈0.002；动作幅值到 20；torch 在训练的 bf16 autocast 下运行） | 导出无误 |
| (b) `f1_sim2sim.py` 在 reset 状态算出的观测 vs 原生第 0 帧观测（逐元素） | 最大差 1.8e-7 / 1.2e-7 / 3.6e-7 / 1.2e-7，六个块（含 6D 相对姿态的元素顺序）全部一致；原生历史前 10 帧全等于第 0 帧观测 | obs 布局数值验证通过 |
| (c) 原生轨迹 → `_motion.npz` → `check_motion_f1.py`（8 帧@50 Hz） | 右脚平贴率 **86.1%**（CPU MuJoCo 86.4%）；左脚 94.5%（94.8%）；pitch p95 右脚 12.98°（13.0°）。其余 3 段原生 92.8/94.0、100/100、98.0/100 | 两套物理栈一致：A4 未过不是工具或物理栈差异 |

原生回放的其它量与 CPU MuJoCo 回放对照（`eval/native/*_compare.json`）：4 段都整段未触发终止；A2 8.2/9.8/7.5/44.0 mm（CPU：8.2/9.4/7.4/44.5）；A3 0.0308/0.0353/0.0319/0.0649（CPU：0.0310/0.0354/0.0320/0.0651）；两套轨迹逐帧关节差均值 0.0008–0.0033 rad、根位置差 1–10 mm。

归因：**策略/数据侧的跟踪精度**，不是 sim2sim 工具、导出或物理栈差异。右踝 pitch 的分解（dance1_subject3_255_706，原生记录）：策略的 PD 目标比参考高 +0.14 rad（学到的 PD 下垂补偿，对应 7.4 N·m），实际关节只高 +0.018 rad；但在 f=315–340（参考脚掌 pitch 9.3–9.9° 的踮脚段）目标比参考高 +0.216 rad、实际高 +0.092 rad——策略给的目标在这些帧过冲，不是 PD/接触把正确目标拉偏。

过程记录：676（平台清空含 `% & =` 的启动脚本）、685（原生回放整段 749 步完成，但校验按整批喂 fixed-batch ONNX 报错、产物未发布）、731/684/748/749/762/763/779/780（`uv sync` 在 download.pytorch.org 停滞、回退代码的三个 bug：正则组号、残留 `.venv/.lock`、轮子文件名 `%2B`）——bootstrap 现为：直连 uv sync 限时 12 min，失败则从阿里云 pytorch-wheels 镜像取同一 torch 轮子（sha256 对 uv.lock 校验）并以 `uv run --no-sync` 运行。801 一次跑通。

## 8. v2：36000 迭代（单变量对照 v1 的 12000；lab_notebook exp_11393470）

假设：三倍迭代把脚掌姿态的跟踪误差压低 20–40%，使 A4 右脚从 86.4% 升到 ≥ 90%。配置与 v1 完全相同（数据、配方、seed 0、kp/kd、bootstrap），只改 `--iterations 36000`；TASK_20261127_800（账号 83，23:29–01:39，1.72 h，5.85 it/s）。

结果（`eval/f1_dance_v2_36k/`，`last.pt` = 36000 it 的导出）：

| 片段 | A1 | A2 mm（限） | A3 rad | A4 % L/R（限 90） | A5 % | 判定 |
|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | 否 | 11.9（50） | 0.0376 | 95.7 / **81.3 ✗** | 0.00 | ✗ |
| dance2_subject1_352_795 | 否 | 9.4（50） | 0.0356 | 92.3 / 94.3 | 0.27 | ✓ |
| dance2_subject4_2835_2925 | 否 | 9.6（50） | 0.0356 | 100 / 100 | 0.00 | ✓ |
| dance2_subject3_300_450（held-out） | 否 | 44.4（80） | 0.0709 | 95.6 / 98.8 | 0.00 | ✓ |

**假设被证否**：终态比 v1 差（A4 81.3% vs 86.4%，A2 11.9 vs 8.2 mm）。训练日志（`train_log.csv`）说明原因：26k–32k 仍健康（wm_err8 0.086→0.079，比 12k 的 0.096 略好），但 33k–36k 发散（v_loss 0.002→637→4232，wm_err8 0.29，term_frac 15%→3.6%）；`last.pt` 取的是发散后的策略。周期 checkpoint（26k/28k/30k/32k）保留了发散前的策略，见 §9。

注：见 §10 的种子方差实验（seed 1 与 seed 0 的 A4 完全相同）。

## 9. v2 的周期 checkpoint（训练侧选择，TASK_20261128_038）

为了不让终态发散掩盖"多训是否有用"，用 PartyMimic 自带的 `evaluate.py`（13 段库各从第 0 帧回放一次、无随机化；训练侧准则，在看任何验收回放之前定下）评估发散前的四个周期 checkpoint：

| checkpoint | 归一化回报（逐帧加权） | 失败片段数 | 平均进度 |
|---|---|---|---|
| 26000 | **0.9160** | 0 | 1.00 |
| 28000 | 0.9159 | 0 | 1.00 |
| 30000 | 0.9157 | 0 | 1.00 |
| 32000 | 0.9156 | 0 | 1.00 |

四者几乎相同（差异在第四位小数），按准则取 26000；导出 ONNX 后跑预注册 A1–A5（`eval/f1_dance_v2_36k/ckpts/acceptance/`）：

| 片段 | A1 | A2 mm（限） | A3 rad | A4 % L/R（限 90） | A5 % | 判定 |
|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | 否 | 8.4（50） | 0.0309 | 96.8 / **85.6 ✗** | 0.00 | ✗ |
| dance2_subject1_352_795 | 否 | 9.1（50） | 0.0346 | 92.7 / 94.1 | 0.27 | ✓ |
| dance2_subject4_2835_2925 | 否 | 7.9（50） | 0.0326 | 100 / 100 | 0.00 | ✓ |
| dance2_subject3_300_450（held-out） | 否 | 45.8（80） | 0.0633 | 94.8 / 94.8 | 0.00 | ✓ |

与 v1（12k）几乎逐项相同（A4 右脚 85.6% vs 86.4%，A2 8.4 vs 8.2 mm）。**结论：加迭代不改变脚掌平贴率**——A4 的差距是这个配方 + 项目 kp/kd + 这批数据下策略跟踪精度的稳定表现，不是训练不足。按预注册的止损分支，不再追加训练。

顺带的跨方法参照：PartyMimic 自己的评估口径下（它以"归一化回报 ≥ 0.82"为跟踪成功线），该策略在 13 段库上为 0.916、无失败片段；本项目的门（A4 脚掌平贴率）比它更严，专盯用户关心的踮脚/侧脚。

## 10. A4 攻关：种子 / 奖励选项 / 数据侧（各一次单变量实验，均按预注册 A1–A5 重判）

| 策略（任务） | 单变量 | A4 右脚 %（dance1_subject3） | A2 mm（训练 3 段 / held-out） | A3 rad | 段通过 |
|---|---|---|---|---|---|
| v1 12k（TASK_20261127_632） | — | 86.4 | 8.2 / 9.4 / 7.4 / 44.5 | 0.031–0.065 | 3/4 |
| v2 36k 终态（TASK_20261127_800） | 迭代 36k（33k 后发散） | 81.3 | 11.9 / 9.4 / 9.6 / 44.4 | 0.036–0.071 | 3/4 |
| v2 @26k（TASK_20261128_038，训练侧选择） | 同上，取发散前最佳 | 85.6 | 8.4 / 9.1 / 7.9 / 45.8 | 0.031–0.063 | 3/4 |
| seed 1（TASK_20261128_062） | seed 0→1 | **86.4** | 8.6 / 9.3 / 7.5 / 48.6 | 0.032–0.066 | 3/4 |
| +contact_reward 0.25（TASK_20261128_063） | PartyMimic InstantTrack 接触奖励 | 84.7 | 8.5 / 9.4 / 8.0 / 51.9 | 0.032–0.065 | 3/4 |
| flat85 库（TASK_20261128_064） | 训练库只留双脚平贴 ≥85% 的 8 段（53.5 s） | 87.1 | 8.1 / 9.1 / 7.9 / 40.7 | 0.030–0.069 | 3/4 |

六个策略在该片段的右脚平贴率落在 81–87%，与 seed、迭代数、接触奖励、训练片段筛选都无关；A1/A2/A3/A5 在所有实验中都通过。

数据侧的可行边界（契约第 4 条"数据不足则自行重定向、明确过门"）：
- 8 个 LAFAN1 舞蹈源（dance1_subject1–3、dance2_subject1–5，即 LAFAN1 的全部舞蹈文件）的全部扫窗结果（90/150/300 帧）里，过物理门（1–6、8、9）且双脚平贴 ≥80% 的窗口共 20 个，**全部已在 13 段库或 held-out 中**，没有可补的合格窗口；dance1_subject1/2、dance2_subject2/5 因平贴率（60–80%）或自碰撞没有任何合格窗口。
- UMR 的 F1 数据对应 F1.5 版模型路径、URDF 关节顺序，其唯一舞蹈片段未过九门（A14 核对），不能直接入库。
- 现有来源内唯一可做的数据侧实验是 flat85（去掉平贴率最低的 5 段）：+0.7 pp，仍差 2.9 pp。
- 再往上只剩"改重定向配方把参考脚掌压平"（如提高 GMR 的脚掌旋转权重）。这会改变预注册验收片段的参考动作本身（该段参考右脚平贴率 93.7%、踮脚段 pitch 9.3–9.9°），属于更换测试对象，本次**未做**，需用户决定是否重新预注册验收片段。

结论：在 PartyMimic 配方、项目 kp/kd、现有数据与九门标准下，A4 在 `dance1_subject3_255_706` 上的差距（约 3–4 pp）是策略脚掌姿态跟踪精度的稳定表现；舞蹈验收门 **3/4 段通过，未全过**。所有阈值与判定脚本未改。

## 7. 复现

```bash
# 训练（gradmotion）
gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --tag f1_dance_v1
# 下载（work/gm.sh / work/gm_fetch_models.sh 为本地辅助脚本）后：
python tools/f1_acceptance.py --onnx_dir eval/f1_dance_v1 --tag f1_dance_v1 --out eval/f1_dance_v1/acceptance
python tools/f1_render_compare.py --rollout eval/f1_dance_v1/acceptance/*.npz --out videos/f1_dance_v1_compare.mp4 --stride 2 --quality 7
```

## 11. v6 重新预注册：压平参考脚掌 → 重训 → 重判（2026-11-28，用户授权选项 b；lab_notebook exp_af737447 / exp_c0d36761）

### 11.1 为什么改参考、改了什么、没改什么

§10 证明：在项目 kp/kd、PartyMimic 配方与 v5 参考下，`dance1_subject3_255_706` 的 A4 右脚在 6 个策略上稳定停在 81–87%，而参考自身只有 93.7%（踮脚段 sole pitch 9.3–9.9°，距 10° 门限 0.1–0.7°）；8 个 LAFAN 舞蹈源中所有过物理门且双脚 ≥80% 平贴的窗口都已入库。向用户提出 (a) 接受 3/4 /(b) 改重定向压平该段参考脚掌并重新预注册 /(c) 放宽约束，**用户选 (b)**。

- 配方 v6 = v5 GMR + 脚掌平贴压缩（`tools/f1_flatten_feet.py`，细节见 `docs/retarget_gates.md` §6）：只在该脚支撑期（触地连续 ≥5 帧@30 fps）内，把 sole pitch 超过 4°、sole roll 超过 3° 的部分各乘 0.2，只改踝 pitch/roll（FK 实测增益，单关节改动 ≤0.35 rad，支撑边缘 ±3 帧渐变、5 帧平滑），根高只升不降；髋/膝/躯干/手臂、根 xy 与朝向不变，摆动腿不变。
- **不变**：4 个验收片段的身份（同一帧区间）、A1–A5 阈值、判定脚本与口径（`docs/acceptance_plan.md` 修订 v2）。九门阈值不变。
- 代价：踮脚被压平，与 LAFAN1 原舞者的脚掌姿态不再一致（授权的取舍）；验收片段参考平贴率 97.2/93.7 → 100/100、90.2/93.3 → 98.3/99.4、100/100 → 100/100、held-out 90.5/100 → 100/100（`docs/retarget_gate_table.md`）。

### 11.2 两步数据侧修复与结果（全部按预注册 A1–A5 判定，阈值未改）

| 步 | 训练库 | 任务 / seed | dance1_subject3_255_706 | dance2_subject1_352_795 | dance2_subject4_2835_2925 | held-out dance2_subject3_300_450 | 总结 |
|---|---|---|---|---|---|---|---|
| v3flat | 14 段 / 85 s（v6，不重叠窗口） | TASK_20261128_101 / 0 | A2 8.4 · A3 0.0318 · A4 98.1/98.3 | 9.4 · 0.0358 · 98.0/98.9 | 7.8 · 0.0337 · 100/100 | 43.0 · 0.0581 · **71.9/81.0 ✗** | 3/4：训练段全过，**held-out A4 未过**（未见动作上脚掌 pitch 偏到 −10…−17°，参考 −2°） |
| v3flat | 同上 | TASK_20261128_102 / 1 | 8.3 · 0.0312 · 98.3/98.4 | 9.5 · 0.0352 · 98.5/98.3 | 7.8 · 0.0327 · 100/100 | 39.0 · 0.0547 · **95.6/88.8 ✗**（右脚 roll p95 10.4° > 8°） | 3/4，同上 |
| **v6b** | **49 段 / 232 s**（v6 扫窗全部九门窗口，允许重叠；验收 npz 与 14 段版逐字节相同） | **TASK_20261128_111 / 0** | 9.0 · 0.0334 · **97.7/97.3 ✓** | 8.9 · 0.0347 · **98.3/98.9 ✓** | 8.3 · 0.0333 · **100/100 ✓** | 37.2 · 0.0526 · **100/100 ✓** | **4/4 PASS**（A1 全程不倒，A5 0 / 0.54 / 0 / 0%） |
| v6b | 同上 | TASK_20261128_112 / 1 | 9.3 · 0.0326 · 97.7/96.9 ✓ | 9.4 · 0.0362 · 97.2/98.8 ✓ | **跌倒 @145/149 帧 ✗（A1）**（跌倒前 A2 16.0，A4 99.3/96.6） | 39.1 · 0.0574 · 94.4/100 ✓ | 3/4：**同配置 seed 1 未过**（训练末期 term_frac 升到 0.18） |
| v6b（复跑） | 同上 | TASK_20261128_134 / 2 | 10.1 · 0.0378 · **98.5/95.5 ✓** | 9.1 · 0.0353 · **97.9/98.5 ✓** | 8.1 · 0.0329 · **100/100 ✓** | 38.7 · 0.0575 · **95.2/94.8 ✓** | **4/4 PASS**（从零独立训练的复现；配置 3 个 seed 中 2 个通过） |

（A2 单位 mm，A3 单位 rad，A4 为左/右脚 %；各段 A5 均 ≤0.68%。产物：`eval/f1_dance_v3flat_s0|s1/`、`eval/f1_dance_v6b_s0|s1/`，判定文件 `acceptance/acceptance.md|json`。）

读法：
1. 压平参考让训练段的 A4 从 81–87% 直接到 97–100%（两个 seed、两次训练一致）——v5 的未过确实是"参考 pitch 卡在门限边缘 + 策略 ~3° 过冲"，不是训练能消掉的误差。
2. 只换参考（85 s 库）时 held-out 段 A4 不过：策略在未见过的 5 s 片段上脚掌姿态偏 10–14°（身体跟踪 A2 仍 39–43 mm 通过）。按契约第 4 条回到数据侧：v6 扫窗得到的全部 49 个九门窗口入库（232 s），held-out A4 → 100/100（seed 0）、94.4/100（seed 1）。
3. 交付策略 `f1_dance_v6b_s0` 通过预注册全部门；**seed 1 在 3 s 片段最后 4 帧跌倒**，而 **seed 2（从零独立训练）同样 4/4 通过**（held-out A4 95.2/94.8）：该配置 3 个 seed 中 2 个通过，通过不是对种子完全稳健的，但已独立复现一次。

### 11.3 交付策略的逐门实测（`f1_dance_v6b_s0`，`eval/f1_dance_v6b_s0/acceptance/`）

| 片段 | 类型 | 帧数 | A1 | A2 局部 body 误差 mm（限） | A3 关节误差 rad（限） | A4 平贴率 L/R %（限） | A5 内收 %（限） | 判定 |
|---|---|---|---|---|---|---|---|---|
| dance1_subject3_255_706 | 训练 | 750/750 | 不倒 | 9.0（50） | 0.0334（0.20） | 97.7 / 97.3（90） | 0.00（3.0） | ✓ |
| dance2_subject1_352_795 | 训练 | 737/737 | 不倒 | 8.9（50） | 0.0347（0.20） | 98.3 / 98.9（90） | 0.54（3.0） | ✓ |
| dance2_subject4_2835_2925 | 训练 | 149/149 | 不倒 | 8.3（50） | 0.0333（0.20） | 100.0 / 100.0（90） | 0.00（3.0） | ✓ |
| dance2_subject3_300_450 | **held-out** | 249/249 | 不倒 | 37.2（80） | 0.0526（0.20） | 100.0 / 100.0（90） | 0.00（3.0） | ✓ |

A4 支撑帧数（gate 7 样本量）748/750、710/721、149/149、249/249（均 ≥10，有效）；用九门默认 5 帧支撑定义复算的敏感行相同（97.7/97.3，98.3/98.9，100/100，100/100）。held-out 段的根位置误差 0.137 m、全身世界系误差 0.147 m（A2 只计局部 body 误差，按预注册口径）。训练：gradmotion TASK_20261128_111（账号 85，项目 PRO_20261127_084），12000 it / 4096 envs，0.579 h，`sim_r` 0.82，term 0；命令 `gm-run party_mimic_F/scripts/f1_train.py --smoke_then_full --iterations 12000 --num_envs 4096 --seed 0 --tag f1_dance_v6b_s0`；checkpoint `f1_dance_v6b_s0_last.pt`（OSS 直链见 `gm task model list --task-id TASK_20261128_111`）。训练日志 `eval/f1_dance_v6b_s0/train_log.csv`。

### 11.4 披露

- 参考动作经用户授权修改（脚掌压平），判定片段与阈值未改；v5 参考下的 3/4 结果原样保留在 §3–§10，两套结果并列，不以 v6 结果覆盖 v5。
- 种子稳健性：同配置 3 个 seed 中 seed 0 与 seed 2（TASK_20261128_134，从零独立训练）4/4 通过，seed 1 跌倒；交付 seed 0。未做更多 seed，也未按验收结果挑选 checkpoint（各 run 均用 last.pt）。
- 原生 mjlab 跨栈对照（TASK_20261128_135：`scripts/f1_native_eval.py` 用交付 checkpoint `f1_dance_v6b_s0_last.pt` 在训练栈里回放 4 段，记录在 `eval/native_v6b/`）：与 CPU MuJoCo 验收一致——A4 97.7/97.6、98.2/98.6、100/100、held-out 100/100；A2 8.9 / 9.2 / 8.5 / 37.0 mm（CPU：9.0 / 8.9 / 8.3 / 37.2）；A3 0.0330–0.0527（CPU：0.0334–0.0526）；四段均无终止，最大倾角 0.27–0.63 rad；两栈逐帧关节差均值 0.0006–0.0011 rad、根位置差 1.2–4.8 mm；ONNX 对 torch 动作最大差 0.02–0.04（bf16）。结论：§11.3 的通过不是 sim2sim 工具或物理栈造成的。
- 训练库 232 s 仍远小于论文通用配方（41 h），held-out 只有 1 段 5 s；"held-out 通过"指这一段的 A1–A5，不代表零样本泛化。

## 12. sim2real gap 闭环：领域随机化 → 重训 → 分阶段 sim2sim（2026-12-10）

> 任务：对已真机部署的舞蹈策略 `f1_dance_v6b_s0` 做三类 gap 的闭环改进（腾空踝误差/力矩、双撑 4 Hz 俯仰微晃、
> f=150..225 约 3° 后仰与 CoM_x +2.6–3.2 cm），缩小踝 action_scale，选一支平缓、上下身兼顾的舞蹈导出部署 ONNX。
> 训练在 ucloud（gradmotion 不可用，用户 2026-12-10 修订）；MuJoCo sim2sim 在 ucloud CPU 上跑。
> 代码分支 `sim2real_dr`（GitHub），训练脚本 `scripts/f1_ucloud_sim2real_train.sh`，实验记录 `lab_notebook exp_5b74a802`。

> **勘误（2026-12-11，第二次修复）**：本节里凡是由 CPU MuJoCo 回放“带感知扰动的条件”（real_proxy、姿态倾斜/零偏、观测噪声、com_lean）得出的**跌倒**结论都不成立——那是 `tools/f1_sim2real_metrics.py` v1 的陀螺坐标系缺陷（把已是机体系的 `qvel[3:6]` 又乘了 `R_att^T`），修复后旧包 `f1_dance_dr_v1_a50_s0_ucloud` 在这些条件下都完成整段；另外 v1 的摩擦条件因地面几何列表为空而空操作（real_proxy / hard 的摩擦应读作 1.0）。标称跟踪、摩擦扫描（修复后）、A1–A5 与部署 ONNX 本身不受影响。详见 `docs/sim2sim_report_fix2.md` §2。

### 12.1 DR 配置对表（基线 = 已部署 `f1_dance_v6b_s0` 的 PartyMimic 默认 DR）

| 项 | 基线取值 | dr_v1 取值 | 依据 / 说明 |
|---|---|---|---|
| 摩擦 | 0.3–1.2，每 env 一次 | 0.3–1.2，每 env 一次 | 保留基线；覆盖地面/鞋底摩擦 |
| 关节零偏 | 0.01 rad，每 episode | 踝 0.03 rad，其余 0.01 rad | 踝编码器零位/安装偏差；对应 ~1.7° 的踝零位误差 |
| 质量/质心 | com_body CoM ±2.5/5/5 cm，每 env | com_body 质量 ×0.9–1.1 + CoM x ±4 cm、y/z ±5 cm（均在 com_body/lumbar_pitch_link 系，通过 `body_ipos`）；逐连杆质量 ×0.9–1.1 | 该连杆 6.057 kg / 全身 32.22 kg = 18.8 %，所以 **局部 ±4 cm ⇒ 全身 CoM 仅 ±0.75 cm**；**没有覆盖**用户口述的全身 +2.6–3.2 cm 后移。dr_v2 把局部拉到 ±17 cm（全身 ±3.2 cm）已证伪；**dr_v3 改用躯干 payload（≤6 kg，局部 x ±0.21 m ⇒ 全身 ≈±3.3 cm）**，见 §12.6 |
| 接触柔度 | 无（默认 solref 0.02/1.0） | 脚底 8 个接触球 solref 0.004–0.02 s / 0.8–2.0，每 episode | 脚垫/地板柔度，落地冲击；MuJoCo 对两几何 solref 取平均，脚侧即可改变接触 |
| PD 增益 | 固定 kp/kd | kp ×0.8–1.2，kd ×0.7–1.3，每 episode/关节 | 电机转矩常数、电流环、驱动器差异；对应双撑微晃与腾空踝滞后 |
| 转子惯量/阻尼 | 固定 | armature ×0.8–1.2，被动阻尼 ×0.5–2.0，每 episode/关节 | 踝并联机构的等效惯量/摩擦；腾空期 0.16–0.18 rad 滞后的主要来源 |
| 力矩限幅 | 固定 effort limit | **forcerange ×0.7–1.0，每 episode/关节**（本次新增） | 热/电流限幅；任务点名的“执行器力矩限幅” |
| 动作延迟 | `--act_lag 1,4`（5–20 ms，默认） | 同基线（1–4 子步） | 4 子步 = 整个 20 ms 控制周期，`set_act_lag` 断言 hi ≤ DECIMATION，无法再加宽；**不是新增项** |
| 观测噪声 | joint_pos 0.01 / joint_vel 0.5 / ang_vel 0.2 / gravity 0.05 / ref_ori 0.05 | 0.02 / 0.8 / 0.3 / 0.08 / 0.08 | Table A.1 噪声按 F1 编码器/IMU 链加宽 |
| IMU 安装倾斜/零偏 | 无（`ImuCfg` 未开） | 无状态倾斜 ±2°、陀螺零偏 ±0.02 rad/s，每 episode | 训练栈 stateful IMU 链被 `train.py` 的 CUDA-graph 断言禁用，故用无状态 patch（`patch_partymimic.py`） |
| 观测延迟 | 无 | **dr_v1_delay：0/1 步，hold 0.5** | 已用 `PM_F1_EAGER_COLLECT=1` 训练 12k it（stateful 链，~1 it/s）；real_proxy obs_delay=1 结果混合，见 §12.6 |
| 外部推力 | 无 | 无 | PartyMimic 采集图断言不允许 push；三类 gap 不是抗推/跌倒问题 |

### 12.2 踝 action_scale 对比（任务要求至少一组对照）

`action_scale = 0.25 · effort / kp`：踝 pitch 1.0078、踝 roll 1.2133 rad/单位动作（基线，即已部署策略）。
本次两个候选：

| 策略 | 踝 pitch / roll action_scale | 说明 |
|---|---|---|
| `f1_dance_v6b_s0`（旧，已部署） | 1.0078 / 1.2133 | 基线，12k it，默认 DR |
| `f1_dance_dr_v1_s0_ucloud`（DR-only 对照） | 1.0078 / 1.2133（x1.0） | dr_v1，12k it；隔离 DR 的贡献 |
| **`f1_dance_dr_v1_a50_s0_ucloud`（交付）** | **0.5039 / 0.6067（x0.5）** | dr_v1，12k it；踝目标分辨率加倍 |

### 12.3 训练（ucloud，12k it / 4096 envs / seed 0，上游 8ee9894）

| 策略 | 12k sim_r | term_frac | ep_len | 备注 |
|---|---|---|---|---|
| 旧 `f1_dance_v6b_s0` | 0.8213 | 0 | 103.1 | 基线 |
| DR x1.0 | 0.8485 | 0.00053 | 135.9 | 训练侧回报略高 |
| DR x0.5 | 0.8125 | 0 | 106.3 | 与基线同量级，未因缩小 action_scale 掉点 |

1k 短训对照（同一 ucloud 环境）：sim_rew 0.793 @500（基线 0.796）、0.848 @1000（基线 0.816）、term 0、
wm_err8 0.118 @1000（基线 0.179）——把回合结束移出采集 CUDA 图没有改变训练动力学。
训练日志：`eval/f1_dance_dr_v1_{s0,a50_s0}_ucloud/train_log.csv`；checkpoint `last.pt` 同目录：
`f1_dance_dr_v1_s0_ucloud/last.pt` 135,278,337 B，md5 `902a155cd0d3d6e3ed13da264d158e38`；
`f1_dance_dr_v1_a50_s0_ucloud/last.pt` 135,278,337 B，md5 `ecc0529a02cfe7c5d75b89f45a774fc9`。
`.pt` 被 `.gitignore` 忽略且 >5 MB，未入 git；本地与 ucloud `/root/ucloud-tmp/sim2real_out/` 各一份，
详见各自 `CHECKPOINT.md`。

### 12.4 选定舞蹈与部署 ONNX

`dance2_subject4_6300_6450`（`data/testsets/f1_deploy_select/`）：4.98 s / 249 帧，10 个步伐，单脚支撑 70.7 %，
真实腾空 1.6 %，jerk RMS 405 rad/s³，峰值关节速度 11.7 rad/s，上身速度能量 3.89 rad²/s²、总范围 13.7 rad；
九门全过（平贴 100/98.3 %、内收 0 %、手臂 PASS）。49 段按“平缓 + 上身表现 + 脚步”排序第 1
（`tools/f1_dance_select.py`，`work/dance_select.json`；次优 `dance2_subject4_3450_3600`：单撑 83.9 %、
腾空 4.0 %、jerk 521，作为并列候选）。

交付包 `deliver/deploy_kit/f1_dance_dr_v1_a50_s0_ucloud/`：deploy ONNX（35 MB）+ yaml（action_scale 踝
0.5039/0.6067、kp/kd/q0）+ check.npz + 参考 npz + manifest + README。接口与现有部署一致：
`proprio [930]` / `root_quat_hist [80]` / `ref_joint_pos [348]` / `ref_root [84]` → `action [29]`，
目标 = `q0 + action_scale · action`，50 Hz。对照包 `deliver/deploy_kit/f1_dance_dr_v1_s0_ucloud/`。

deploy 图回放（`tools/f1_deploy_check.py`，CPU MuJoCo）：x0.5 **249/249 成功**，joint_err 0.0444 rad，
body_err_local 14.3 mm，min_base_z 0.536 m；x1.0 249/249 成功，joint_err 0.0456，body_err 14.1 mm。

### 12.5 新旧策略分阶段 sim2sim 对比（选定舞蹈，CPU MuJoCo，ucloud）

**Nominal（训练/部署标称物理，三者都完成 249/249）**

| 阶段 | 指标 | 旧 f1_dance_v6b_s0 | DR x1.0 | **DR x0.5（交付）** |
|---|---|---|---|---|
| 腾空（15–19 帧） | 踝误差 rad | 0.0562 | 0.0601 | **0.0545** |
| | 踝力矩 N·m | 6.68 | 7.43 | **5.20** |
| | wy_std | 0.401 | 0.623 | 0.471 |
| 单脚支撑（189–196 帧） | 踝误差 rad | 0.0633 | 0.0578 | **0.0582** |
| | 踝力矩 N·m | 9.98 | 9.17 | **8.06** |
| | wy_std | 0.556 | 0.537 | 0.539 |
| 双撑（37–44 帧） | 踝误差 rad | 0.0887 | 0.0622 | **0.0574** |
| | 踝力矩 N·m | 11.71 | 10.78 | **10.50** |
| | wy_std | 0.390 | 0.400 | **0.374** |
| 整段 | joint_err rad | 0.0540 | 0.0456 | **0.0445** |
| | 踝误差 / 力矩 | 0.0665 / 9.99 | 0.0588 / 9.34 | **0.0578 / 8.26** |
| | pitch_rel / com_x_rel | 0.13° / −1.16 cm | 0.36° / −1.04 cm | 0.35° / −0.99 cm |

分阶段 pitch_rel / com_x_rel（nominal；robot-minus-reference，正 pitch = 后仰，正 com_x = 重心前移）：

| 阶段 | 旧 pitch_rel / com_x_rel | DR x1.0 | **DR x0.5** |
|---|---|---|---|
| 腾空 | 0.16° / −1.53 cm | −0.19° / −1.72 cm | **0.29° / −1.47 cm** |
| 单脚支撑 | 0.13° / −1.10 cm | 0.41° / −0.97 cm | **0.37° / −0.90 cm** |
| 双撑 | 0.13° / −1.26 cm | 0.36° / −1.10 cm | **0.28° / −1.23 cm** |

**com_lean（com_body 局部 −3 cm ⇒ 全身 CoM ≈ −0.56 cm；旧/对照跌倒，交付完成）**

| 策略 | 结果 | pitch_rel | com_x_rel |
|---|---|---|---|
| 旧 | 跌倒 74/249 | 7.58° | +6.81 cm |
| DR x1.0 | 跌倒 74/249 | 10.96° | +8.61 cm |
| **DR x0.5** | **成功 249/249** | **1.52°** | **−0.82 cm** |

分阶段 pitch_rel / com_x_rel（com_lean；旧/DR x1.0 只统计跌倒前 74 帧，DR x0.5 全 249 帧；旧策略各相位为
3–12 段、最长 3–12 帧，x0.5 为 11–27 段、最长 6–28 帧，分相值仅作方向性参考）：

| 阶段 | 旧（74 帧） | DR x1.0（74 帧） | **DR x0.5（249 帧）** |
|---|---|---|---|
| 腾空 | 11.64° / +9.34 cm | 16.42° / +12.89 cm | **2.65° / +0.89 cm** |
| 单脚支撑 | 6.25° / +5.98 cm | 8.86° / +6.86 cm | **0.88° / −1.53 cm** |
| 双撑 | 4.72° / +5.07 cm | 9.62° / +8.65 cm | **3.79° / +0.98 cm** |

注：本表 com_lean 是 com_body **局部 −3 cm**（lumbar_pitch_link，6.057 kg / 32.22 kg = 18.8 %），**全身 CoM
仅 ≈−0.56 cm**；用户口述的 +2.6–3.2 cm 全身量级见 §12.6 的全身等效扫描（x0.5 在 1.5/2.6/3.2 cm 均跌倒）。

**real_proxy（噪声/延迟/倾斜 + CoM + 接触/执行器扰动；除观测延迟外均在 dr_v1 训练范围内）**

| 策略 | 结果 | pitch_rel | com_x_rel |
|---|---|---|---|
| 旧 | 跌倒 51/249 | 3.94° | +1.29 cm |
| DR x1.0 | 跌倒 55/249 | 3.74° | +0.11 cm |
| DR x0.5 | 跌倒 62/249 | 3.80° | −1.18 cm |

部署包旧参考 `dance1_subject3_255_706` 上的旧策略 nominal：joint_err 0.0334、body_err_local 9.0 mm、双撑
wy_std 0.298；**该参考没有真实腾空相（0 帧）**，用户口述的“腾空期 0.06 rad / 2 N·m”无法在这段参考上复现，
选定舞蹈有 15–19 帧真实腾空，可作为真机腾空复测对象。com_lean 在该参考上给出两个 **同处 0.56 cm 全身
量级但结果相反** 的运行：局部 −3.0 cm（`eval/f1_sim2real/old_dance1_comlean_local3.json`）pitch_rel 2.63°、
com_x_rel +1.05 cm、338 帧跌倒；局部 −2.98 cm（`eval/f1_sim2real/sweep_old_dance1_0.56.json`）pitch_rel
−0.62°、完成 750/750。该片段在约 0.56 cm 处于**稳定边界**，0.02 cm 的局部偏移差即可翻转结果；因此不能
说“复现了用户约 3° 后仰”，只能说在该量级附近旧策略处于临界。

### 12.6 结论：缩小了多少，哪些仍未解决

**已缩小（相对旧策略，选定舞蹈；仅列可信项）**

1. **单脚支撑跟踪没有被牺牲，且整体 nominal 跟踪改善**：单撑踝误差 0.0633 → 0.0582（−8 %），
   单撑踝力矩 9.98 → 8.06（−19 %），joint_err 0.0540 → 0.0445（−18 %）；整段踝误差 0.0665 → 0.0578
   （−13 %），整段踝力矩 9.99 → 8.26（−17 %）。
2. **局部 0.56 cm 量级的机制证据（不外推到用户量级）**：com_lean 的 com_body 局部 −3 cm（全身 ≈−0.56 cm）
   下，x0.5 完成 249/249（整段 pitch_rel 1.52°，com_x_rel −0.82 cm），旧/DR x1.0 在 74 帧跌倒（7.58°/10.96°）。
   同一 0.56 cm 量级的全身等效扫描（局部 −2.98 cm）给出 2.66°/+0.36 cm——该片段对偏移敏感，但两次都远小于
   旧策略 7.58°。这说明 x0.5 在**局部 0.56 cm 全身**量级上比 DR-only 更稳；但用户口述的是全身 +2.6–3.2 cm，
   见下方未解决。

> 腾空相、双撑 4 Hz 与用户量级 CoM 的分相数字见下方“仍未解决”：该片段腾空/双撑是 60–200 ms 碎帧，
> 不能作为 gap #1/#2 已缩小的证据；CoM 扫描见 `eval/f1_sim2real/sweep_*.json`。

**仍未解决 / 待真机确认**

* **gap #3 用户量级 CoM 未覆盖**：训练 DR 的 `com_range` 是 com_body（lumbar_pitch_link，6.057 kg /
  32.22 kg = 18.8 %）局部 ±4 cm ⇒ **全身 CoM 仅 ±0.75 cm**，没有覆盖用户口述的 +2.6–3.2 cm。按全身等效
  扫描（`scripts/f1_ucloud_com_sweep.sh`；`eval/f1_sim2real/sweep_<policy>_<clip>_<cm>.json`，cm =
  0.56/1.5/2.6/3.2）：
  - 选定舞蹈 `dance2_subject4_6300_6450`：x0.5 在 0.56 cm 完成 249/249（pitch_rel 2.66°，com_x_rel +0.36 cm），
    在 1.5/2.6/3.2 cm 分别在 125/80/87 帧跌倒；旧策略 0.56 cm 跌倒 73；DR x1.0 跌倒 74。
  - 部署旧参考 `dance1_subject3_255_706`：x0.5 在 0.56/1.5 cm 跌倒（596/598 帧），2.6/3.2 cm 反而完成 750
    （非单调、片段相关，不能当作鲁棒性证据）；DR x1.0 在 0.56–3.2 cm 全部完成 750；旧策略 0.56 cm 的两次
    运行（局部 −3.0 vs −2.98 cm）分别为 338 帧跌倒 / 750 完成，**0.02 cm 即翻转——该片段在 0.56 cm 处于
    临界**；1.5/2.6/3.2 cm 跌倒（71/50/44 帧）。
  - 代价披露：x0.5 在 0.56 cm com_lean 下 joint_err 0.1038（nominal 0.0445）、wy_std_all 1.334（nominal 0.515）；
    分相位 pitch_rel 腾空 2.65°、单撑 0.88°、双撑 3.79°（27 帧/11 段/最长 6 帧，与用户 ~3° 同量级）——
    是以改变步态为代价完成整段，不是无代价地“消除后仰”。
  结论：**质心 DR 未覆盖用户量级，gap #3 仅在全身 CoM ≤0.56 cm 下验证**。
  **已尝试加宽连杆 CoM（dr_v2：com_range x ±0.17 m ⇒ 全身 ±3.2 cm）并在 ucloud 重训 12k it（踝 x0.5；
  x1.0 对照）**：结果**证伪**——nominal 单撑踝误差 0.0582 → 0.0616（+5.8 %）、joint_err 0.0445 → 0.0521
  （+17 %）；全身等效扫描 0.56/1.5/2.6/3.2 cm 在选定舞蹈与部署旧参考上**全部跌倒**（x0.5：选定
  79/80/84/80 帧，部署 50/42/40/39 帧；x1.0 仅在部署参考 0.56–2.6 cm 完成 750，3.2 cm 跌倒 592）。
  说明把 lumbar_pitch_link 的 CoM 局部拉到 ±17 cm 不是可行的 payload 等效。
  **随后走完 payload 路线（dr_v3 / dr_v3_mid）**：在 lumbar_pitch_link 上加躯干 payload 质量点
  （≤6 kg / ≤2.6 kg，局部 x ±0.21 m ⇒ 全身 CoM ≈ ±3.3 / ±1.6 cm），踝 x0.5，12k it，ucloud。
  - nominal 选定舞蹈：dr_v3 joint_err 0.0469（dr_v1 x0.5 0.0445，+5.4 %）、单撑踝误差 0.0606
    （0.0582，+4.1 %）、踝力矩 7.72（8.06，−4.2 %）、双撑 wy_std 0.417（0.374，+11.5 %）；
    dr_v3_mid 单撑 0.0666（+14.4 %），剂量更差。
  - **部署参考 dance1 的 nominal 新旧对照（“原本已对齐”的单撑未被牺牲）**：旧 0.0395 / 7.07，
    dr_v1 x0.5 0.0393 / 7.11（−0.5 % / +0.6 %），**dr_v3 0.0357 / 6.76（−9.6 % / −4.4 %）**，
    dr_v3_mid 0.0369 / 6.67（−6.6 % / −5.7 %），dr_v1_delay 0.0377 / 6.66（−4.6 % / −5.8 %）；
    双撑 wy_std 旧 0.298 → 0.288–0.296。
  - 全身等效扫描（dance1）：dr_v3 在 0.56/1.5/2.6 cm 完成 750，3.2 cm 跌倒 635；dr_v3_mid
    0.56/1.5/2.6 cm 完成 750，3.2 cm 跌倒 615；dr_v1 x0.5 在 0.56/1.5 cm 跌倒、2.6/3.2 cm 反而完成
    （非单调）。**payload 路线把 dance1 的可覆盖全身 CoM 提到 2.6 cm，但 3.2 cm 仍未覆盖。**
  - 选定舞蹈：dr_v3/dr_v3_mid 在 0.56–3.2 cm 全部跌倒（98/84/86/138 与 102/156/75/79 帧）；
    该片段对 CoM 偏移更敏感，payload 剂量不是决定因素。
  阴性/部分结果产物：`scripts/f1_ucloud_sim2real_train_v3.sh`、`eval/f1_dance_dr_v3_{a50,mid}_a50_s0_ucloud/`、
  `eval/f1_sim2real/v3_*.json`；dr_v3 作为部署参考候选放在
  `deliver/deploy_kit/f1_dance_dr_v3_a50_s0_ucloud/`，不替换主交付（选定舞蹈仍用 dr_v1 x0.5）。
  **Blocked（需用户决定）**：(a) CoM_x 的定义（相对点：踝中点/根/支撑中心？坐标系？滤波/窗口？）；
  (b) 部署目标是 dance1 还是选定舞蹈：dance1 上 dr_v3 覆盖到 2.6 cm，选定舞蹈上任何策略都未超过
  0.56 cm；(c) 是否接受 2.6 cm 覆盖（dr_v3）还是继续寻找 3.2 cm 的机制。在确认前不再追加训练。
* **观测延迟 DR 已训练（dr_v1_delay）但 real_proxy 未改善**：用 `PM_F1_EAGER_COLLECT=1` + stateful
  0/1 步延迟（hold 0.5）训练 12k it（~1 it/s）；nominal dance1 单撑 0.0377（旧 0.0395，−4.6 %）、
  选定舞蹈 0.0629（dr_v1 x0.5 0.0582，+8.1 %）。real_proxy obs_delay=1（seed 0/1）：dr_v1_delay
  53/93 帧 vs dr_v1 x0.5 62/76，两者都跌倒；d=0 67/64 vs 137/72。**延迟训练没有牺牲 dance1 的
  单撑跟踪，但没有解决 real_proxy 跌倒**——观测延迟不是唯一限制，其余扰动组合仍是限制因素。
  代码位置：`train.py` 的 stateful 断言已改为 `PM_F1_EAGER_COLLECT=1` 时跳过
  （`tools/patch_partymimic.py::patch_stateful_eager`），`_collect_core` 的 eager 分支见
  `patch_collect_eager_switch`。
* **real_proxy 压力测试仍跌倒，观测延迟是主要放大因素但不是唯一原因**：obs_delay=0 vs 1 对照
  （`eval/f1_sim2real/real_proxy_d{0,1}_<policy>.json`）：旧 91 vs 51 帧、DR x1.0 69 vs 55、x0.5 137 vs 62；
  1 步观测延迟使跌倒提前 14–75 帧。d=0 仍跌倒，说明其余扰动的组合也有贡献。除观测延迟外，real_proxy 的
  kp/kd/armature/damping/effort/friction/solref/噪声/倾斜范围都在 dr_v1 训练范围内；此前“组合超出训练分布”
  的表述应改为“观测延迟未训练 + 多项扰动的组合”。延迟训练（dr_v1_delay）后 d=1 仍跌倒 53/93 帧，
  确认其余扰动也是限制（见上一条）。
* **双撑 4 Hz 微晃：sim 内无法判定、基本未动**。可信指标只有双撑 wy_std 0.390 → 0.374（−4 %）。该片段
  双撑是 10/12 段 ≤0.2 s 的碎片，3–5 Hz 带内只有 1 个 FFT bin（4.05 vs 3.95 Hz），拼接带通的 −61 % 与
  PSD 5.4→2.6 Hz 是分段/分箱伪影（同法 2–8 Hz +27 %、逐段去趋势 −28 %、一阶差分 −7 %、二阶差分 +32 %、
  仅打乱段均值偏置即可在 0.006–0.218 间变化）；连续带通只有双撑 −4.5 %、整段 −5.6 %。4 Hz 本身要等真机
  频谱；不要用这段的拼接指标下结论。
* **腾空相：用库内三个高腾空片段复测，gap #1 仍未判定**：`dance2_subject3_1305_1395`（足离地 35.6 %）、
  `2655_2745`（23.5 %）、`2610_2700`（12.1 %）的**真实无接触**腾空仍只有 2–28 帧（3–9 段、最长 1–6 帧 =
  20–120 ms）；库里的“腾空”主要是抬脚（足离地），不是双脚无接触。nominal 腾空踝误差/力矩：2655 上
  dr0.5 0.0656/4.07 vs 旧 0.0712/5.27（−8 %/−23 %）；2610 上 0.0481/4.90 vs 0.055/4.63（−13 %/+6 %）；
  1305 上 dr0.5 仅 2 帧（无效），dr1.0 0.0863 vs 旧 0.0821（+5 %）。real_proxy：1305 三策略都完成；
  2655 三策略都跌倒；2610 仅 dr0.5 完成 149/149（腾空 0.0965/8.96）。结论：gap #1 在现有片段上
  **没有一致的缩小**，真实无接触窗口太短；需要真机腾空数据或专门构造的连续腾空片段。原始 JSON：
  `eval/f1_sim2real/multi_<policy>_<clip>_<cond>.json`。
* **gradmotion 不可用**：TASK_20261210_337/338 只创建未运行；实际训练在 ucloud 完成（脚本
  `scripts/f1_ucloud_sim2real_train.sh`，日志/ checkpoint 在 `eval/f1_dance_dr_v1_*_ucloud/`）。

### 12.7 需要用户在真机上采集/确认

1. 部署播放的片段与三项指标的口径：是否即部署包里的 `dance1_subject3_255_706`？腾空期如何定义（双脚离地
   力阈值/时间窗）？踝力矩取哪个关节、均值还是峰值？双撑 wy_std 的窗口与滤波？**CoM_x 的定义**（相对点：
   踝中点/根/支撑中心？坐标系？是否滤波/窗口平均？）——这决定“+2.6–3.2 cm”是全身 CoM 还是局部连杆量。
2. 在选定舞蹈 `dance2_subject4_6300_6450` 上采集：单脚支撑/腾空/双撑分相的踝跟踪误差与踝力矩、双撑 wy_std
   与 4 Hz 频谱、f=150..225（或对应窗口）的俯仰角与 CoM_x。
3. 真机 IMU 安装倾斜/零偏、关节零偏、PD 增益/力矩限幅、控制/观测延迟的实测值，用于校准 DR 范围。
4. **观测延迟**：已用 `PM_F1_EAGER_COLLECT=1` 训练 dr_v1_delay（12k it，3.35 h，~1 it/s）；dance1 单撑
   未退化（−4.6 %），但 real_proxy d=1 仍跌倒（53/93 vs 62/76）。请用户确认是否值得为延迟训练付出约
   2 倍吞吐，或优先解决其余扰动（接触/执行器/CoM）。

### 12.8 披露

* 所有训练/sim2sim 在 ucloud（CPU MuJoCo 3.11，训练栈 mjlab/MuJoCo-Warp 8ee9894）；gradmotion 任务
  TASK_20261210_337/338 因平台不可用未运行。
* 对比视频：`videos/f1_sim2real_dance2_6300_6450_old.mp4`（参考｜旧策略）与
  `videos/f1_sim2real_dance2_6300_6450_new.mp4`（参考｜交付策略），各 5.0 s / 25 fps / 360×360。
* 4 Hz 频带分析（更正）：`tools/f1_wy_band.py` 先对整段 249 帧连续 wy 做 3–5 Hz 带通，再按相位掩码取
  RMS（`band_rms_double_contig`），并输出相位段普查与有效性守卫；输入 `eval/f1_sim2real/wy_{old,dr0.5}.npz`，
  结果 `eval/f1_sim2real/wy_band.json`。该片段双撑 10/12 段、最长 10 帧（0.2 s）< 3 Hz 一个周期（17 帧），
  带内仅 1 个 bin，`double_valid=false`；连续带通双撑 0.16567 → 0.15826（−4.5 %），整段 0.12372 →
  0.11683（−5.6 %）。此前写的 −61 %/PSD 5.4→2.6 Hz 是拼接伪影，已从结论中删除。
* 相位段普查（`eval/f1_sim2real/{old_nominal,dr0.5_nominal}.json`，`tools/f1_sim2real_metrics.py` 的
  `segments`/`longest_frames`/`longest_s`）：nominal 腾空 9/7 段、最长 3/4 帧（0.06/0.08 s）；双撑 10/12 段、
  最长 10 帧（0.2 s）；单撑 17/19 段、最长 36/59 帧（0.72/1.18 s）。腾空/双撑都短于一个 3 Hz 周期，
  分相带通与碎帧统计不可用于判定 gap #1/#2。
* 全身 CoM 等效扫描：`scripts/f1_ucloud_com_sweep.sh` 把全身 CoM 位移换算为 com_body 局部偏移
  （local = whole_body / 0.1879；lumbar_pitch_link 6.057 kg / 32.22 kg），3 策略 × 2 片段 × 4 量级
  （0.56/1.5/2.6/3.2 cm）；原始 JSON `eval/f1_sim2real/sweep_<policy>_<clip>_<cm>.json`。
* dr_v2 阴性结果：`scripts/f1_ucloud_sim2real_train_v2.sh`（com_range x ±0.17 m ⇒ 全身 ±3.2 cm），
  `eval/f1_dance_dr_v2_{a50,s0}_s0_ucloud/`（train_log.csv、last.pt），`eval/f1_sim2real/v2_*.json`；
  nominal 单撑 +5.8 %、全身 0.56–3.2 cm 扫描全跌倒 → 证伪，不进入交付包。
* dr_v3 / dr_v3_mid payload：`scripts/f1_ucloud_sim2real_train_v3.sh`，
  `eval/f1_dance_dr_v3_{a50,mid}_a50_s0_ucloud/`（train_log.csv、last.pt、CHECKPOINT.md），
  `eval/f1_sim2real/v3_*.json`；dr_v3 候选包 `deliver/deploy_kit/f1_dance_dr_v3_a50_s0_ucloud/`。
* dr_v1_delay：`eval/f1_dance_dr_v1_delay_a50_s0_ucloud/`（train_log.csv、last.pt、CHECKPOINT.md），
  `eval/f1_sim2real/v3_real_proxy_delay_*.json`；dance1 单撑未退化但 real_proxy 未改善，不进入交付包。
* 多腾空片段复测：`scripts/f1_ucloud_multi_flight.sh`，3 片段 × 3 策略 × nominal/real_proxy；原始 JSON
  `eval/f1_sim2real/multi_<policy>_<clip>_<cond>.json`；真实无接触腾空仅 2–28 帧（3–9 段、最长 1–6 帧）。
* 观测延迟归因：`eval/f1_sim2real/real_proxy_d{0,1}_<policy>.json`；obs_delay=0/1 对照旧 91/51、
  DR x1.0 69/55、x0.5 137/62 帧——1 步观测延迟是主要放大因素，但 d=0 仍跌倒。
* 部署 ONNX 的数值校验：导出器自检 ONNX vs torch 最大差 6.7e-6；deploy 图 CPU MuJoCo 回放 249/249。
* 旧策略在选定舞蹈上的 nominal joint_err 0.054（高于验收段的 0.033），因为该段更难（10 步、70.7 % 单撑）；
  新旧对比在同一参考、同一工具、同一扰动种子下完成。
