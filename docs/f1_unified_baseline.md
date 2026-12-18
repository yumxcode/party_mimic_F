# 走／跑／Charleston 集成：起点审计

## 起点和归因

从干净的 `charles_diamond_fix2@0ed2bb5820ca40014c01df45d8d5aa1a7705f7ce` 新开特性分支。继续用 D2 源码和实测物理接口作为**实验控制**，不续接 D2 单技能权重或旧命令权重；首个通用模型从零起训，以数据混合为变更，防止把对某个参考的训练后补偿叠加成普适结论。旧实验的否定结论只保留在原库/原上游/原种子范围内，不反推新库，也不标成通过。冻结门见 `f1_unified_acceptance.md`。

## D2：训练／评测／部署版本不可互换

- ucloud `job-0ff9811954b14cf1`：`work/d2/final/ucloud.md` 记录 4915 s，退出 0。远端原训练日志、模型与参考以及 `pm/assets/f1/f1_party.xml` 的 SHA256 再核均一致。`work/d2/run.sh` + `pm/logs/manual_20261216_095403_652/args.json`：seed 0 / 4096 env / 12k / 每 1000 更新保存。关节接口，hist 10、未来 10 帧、obs_err=none、AMP bf16、act_lag `1,4`、contact 0.25、wrist kernel 0.5、wrist std multiplier 0.5；P/W/V 架构和优化超参以 args 原件为准。
- 奖励：`work/d2/pm/src/partymimic/{train,mdp}.py` 的 PartyMimic 跟踪、腕、动作变化、关节界和接触；额外根 xy、根 vxy、支撑脚滑、touchdown slip、swing clearance 权重为 0。`dr_v1_lite`：COM x [−0.025,0.010] m、y/z [−0.03,0.03] m、mass [0.95,1.05]、ankle action scale ×0.5；`PM_F1_TILT_IN_OBS=1` 把 IMU 倾斜／陀螺偏置注入既有观测通道，不增加维数。动态坐标以训练 MDP 为准。
- 耦合余量定义 `min(c−lo, hi−c)`，`c=p±0.68r`，双足四项；软罚 `[-0.50,0.54]`、重定向验收 `[-0.52,0.56]`（准备器用 `[-0.519,0.559]`）、模型四根 tendon 硬边界 `[-0.55,0.59]` 各有用途，不互相冒充。物理 tendon 是有限刚度，仍需对实际子步复核越界。
- `ref6` (`55e01e0b...`) 是原训练 50 Hz / 1016 帧完整目标，来自源 610 帧 / 30 Hz 含首尾过渡的 Charleston（`charles_source_check.md`）；不得用另一个 UMR 舞片或同源 3945 帧自由舞替代。`final/charleston.npz` (`91cd352c...`) 是冻结策略后优化出来的 m16，独立保留。`final/12000.onnx` SHA `b4fe22df...`，四 raw 输入 `proprio`、`root_quat_hist`、`ref_joint_pos`、`ref_root`，输出 `action`；新外部 goal 图需要证明同一 actor 行为，不继承旧图通过状态。D2 的原始 full checkpoint `c1fc8df2...` 与验收 actor-only `1c0d7ce5...` 不是同一个文件。

| D2 12k 回放 | 帧数 | A4 L/R (%) | 硬界 min 余量 (rad)／越界子步 | A2 (mm) | A3 (rad) | 结论 |
|---|---:|---:|---:|---:|---:|---|
| ref6（`work/d2/log12000`） | 1016 | 82.55 / 91.04 | −0.01452／11 | 9.10 | 0.02688 | **未过 A4 和菱形**；A1/2/3/5 和同输入 FP32 动作一致性过 |
| m16 标称 e（`work/d2/final/results.json`） | 1016 | 91.36 / 91.15 | +0.01730／0 | 9.58 | 0.02755 | 9/9 所列 m16 条件过（含旧 8 s、0.1 s 推力条件）；**目标内校正，不证明独立泛化** |

## 走跑和命令：保存的失败基线

| 基线 | 通过数 | 固定回归项 |
|---|---|---|
| `f1_all_e6b_s0` 8k 固定参考 | 舞 4/4；走 2/6；跑 0/6 | B10、LAFAN 快走 W4；慢走和转向留出 W6/W7；跑 R9 0–3.3%（门 3.5%）、转向／倒跑 R6 p90 47.7／36.5 cm，历史 R4 也不过。16 个原生回放不终止，不代表 W/R 过门。 |
| E11a `f1_all_wd_h20_s0` 10k 固定参考 | 走 2/6，舞 4/4，未验跑 | B3 W7 频率比 1.36；倒走 W6 p90 17.7 cm；慢走留出 W4 67.1% L、W6 40.9 cm p90；90° 留出 W6 33.0 cm，参考本身 33.6 cm。 |
| E6b + v1s/ClipLoop | 37/51 | `eval/hybrid_v1s/cmd/acceptance_cmd.json`：侧移误差 0.1851 m/s；1.4 m/s 参考滑速 0.3466 m/s；自动/显式 run2.0 参考滑速 0.5439/0.5327、执行 1.563/1.556 m/s；自动跑/走进入时间 6.20 s/未达；切换峰值 0.518 rad；五段 1.9 m/s 跑执行 1.472–1.489。 |
| E6b + 纯 LocoGen v1s | 37/51 | `eval/locogen_v1s/cmd/acceptance_cmd.json`：纯生成 1.4 前走误差 0.4212 m/s、侧移 0.1629，run2.0 约 1.33 m/s，两段参考滑速不可测；切换峰值 0.413 rad。旧跑速命令结果是回归证据，不是本任务的跑命令闭环要求。 |

`tools/f1_locogen.py` 输入相位四谐波 + cadence + vx/vy/wz + mode one-hot，输出 29q、z/roll/pitch、辅助速度和双触地；步频每足相位推进 `cad*dt/2`。旧 `tools/f1_cmd_stream.py` 默认 centered 根速度可加网络残差，Hybrid 可在走路使用固定片段，不能当新链路。`tools/f1_ref_stream.py` 原 rolling buffer 达上限后派生量与 pose 丢弃不同步；现有短 timeline 掩盖。`tools/f1_closed_loop.py` / `f1_cmd_eval.py` 存在“相对切换前均值”而非预注册最大误差、段缺失可漏判、进入带要求剩余段持续而非0.5 s 等口径偏差；新验收以冻结表和逐帧轨迹为准。旧接口和等价结果见 `reference_stream_interface.md`，E6b 原始图与外部 goal 图同输入动作相同并不证明 D2 模型或生成流等价。
