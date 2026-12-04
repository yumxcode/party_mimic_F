# 跟踪器参考流接口（50 Hz 参考动作流 → f1_all_e6b_s0）

> 阶段 2 产出（2026-12-04）。让冻结的通用跟踪器 `f1_all_e6b_s0`（ckpt 8000）接收**外部实时参考流**，而不是每段动作烘一个 ONNX。代码：`tools/f1_ref_stream.py`（参考流与 goal 特征）、`tools/f1_export_stream_onnx.py`（烘入版 → 外部 goal 版的图手术）、`tools/f1_stream_equiv.py`（逐帧等价验证）、`tools/f1_sim2sim.py --onnx_ext`（CPU MuJoCo 回放）。

## 1. 参考流定义

一帧参考 = **骨盆位置 (3, 世界系, m) + 骨盆四元数 (4, wxyz) + 29 个关节角 (rad, `F1_JOINT_NAMES` = MJCF 顺序)**，50 Hz（控制周期 20 ms）。与 PartyMimic 动作文件（`body_pos_w[:,0]`、`body_quat_w[:,0]`、`joint_pos`、`fps`）同构，`RefStream.from_motion_file()` 读入时走 `MotionLib` 同一套重采样（含 50 Hz 文件也重采样：帧数 = `floor((T-1)/fps/0.02)+1`，可能与 T 差 1 帧）。

派生量（`RefStream.d`，与 `MotionLib.__init__` 完全一致）：根速度 / 关节速度 / 根角速度为中心差分（两端单侧，float32），`root_v_local = R^T v`、`root_w_local = R^T w`。增量更新：实时流每推入一帧只重算受影响的最后两帧（`_update`），单次 O(1)。

## 2. 跟踪器需要的 goal 向量（`RefStream.goal(f)`，730 维）

`goal(f)` = 未来 K=10 帧 `f+1..f+10`（有限片段钳位到末帧；实时流要求已有 `f+K+1` 帧，`ready(f)`）在**当前参考帧 f 的偏航系**下的特征，每帧 73 维：

| 偏移 | 维度 | 含义 |
|---|---|---|
| 0 | 3 | `H^T (p[fut] − p[f])`，H = 当前参考根的偏航矩阵 |
| 3 | 6 | `rot6D(H^T R[fut])`（前两列按行展开） |
| 9 | 3 | `R[fut]^T v[fut]` |
| 12 | 3 | `R[fut]^T w[fut]` |
| 15 | 29 | `q[fut]`（策略的参考-动作直通项 `ref_skip` 从这里取 q_ref(f+1)） |
| 44 | 29 | `qd[fut] × 0.1` |

只依赖参考的 `p, R, v, w, q, qd`，**不需要 FK**；策略观测里的 `motion_anchor_ori_b` 用当前参考帧的根朝向。生成器因此只需输出 §1 的三组量。

## 3. 外部 goal 版 ONNX

`tools/f1_export_stream_onnx.py --baked <烘入版.onnx>`：不重跑导出、不用 torch，直接在烘入版图上做手术：删掉按 `time_step` 查表的 `Gather(goal)`，把 `goal` 设为图输入 `(1,730)`；从输出 `actions` 做死代码消除，删除参考输出（`joint_pos…next_anchor_quat_w`）及其缓冲（goal/q/qd/body_*，8 个初始器）；策略子图原样保留。

```
inputs:  obs_history (1, 10, 99) float32   raw observations, oldest first（q−q0, qd, base_ang_vel(root frame), −R[2,:], prev_action, rot6D(R^T R_ref)）
         goal         (1, 730)  float32   RefStream.goal(f)
outputs: actions      (1, 29)             关节目标 = q0 + action_scale · actions
```

元数据在烘入版基础上加 `reference_interface = external_goal`、`goal_dim`、`goal_layout`、`reference_rate_hz`，去掉 `motion_num_frames`。自检：对烘入版缓冲里的 goal 行，两图动作**逐位相同**（max abs diff 0.0）。

产物：`eval/f1_all_e6b_s0/ckpt8k/stream/f1_all_e6b_s0_ckpt8k_<clip>.stream.onnx`（16 个，36.5 MB，权重同烘入版；不同片段的 stream 文件**策略权重完全相同**，任意一个都可用于任意参考流）。

## 4. 与烘入版的逐帧等价验证（`eval/f1_all_e6b_s0/ckpt8k/stream_equiv.json`）

对 e6b 的 16 个验收片段（走 6、跑 6、舞 4）：

| 项 | 结果 |
|---|---|
| goal 向量：烘入缓冲 vs `RefStream.goal(f)`（全部帧） | max abs diff ≤ **9.2e-5**（float32 运算次序差异；q ≤ 1.4e-5，qd·0.1 ≤ 4.3e-5，根速度 ≤ 2.4e-5 m/s） |
| 策略自检（同一观测 + 同一 goal） | max abs diff **0.0**（位级相同） |
| CPU MuJoCo 闭环回放（同一物理、同一循环，烘入 `--onnx` vs 外部 `--onnx_ext`） | 关节角逐帧 max diff ≤ **1.9e-5 rad**，根位置 ≤ 5e-6 m，动作 ≤ 1.6e-4；16/16 成功、帧数相同；A2/A3 指标相同到 1e-8 |

结论：外部参考流接口与烘入版**等价**；差别来自 float32 噪声，远低于策略自身对参考的敏感度。记录文件 `eval/f1_all_e6b_s0/ckpt8k/stream_equiv.json`，回放 npz 在 `.../stream_equiv_rollouts/`。

## 5. 用法

```bash
# 导出外部 goal 版（任意一个烘入版即可）
python tools/f1_export_stream_onnx.py --baked eval/f1_all_e6b_s0/ckpt8k/f1_all_e6b_s0_ckpt8k_B3_walk1_weichai_f1_29.onnx
# 用参考流接口回放一个动作文件（与烘入版逐帧等价）
python tools/f1_sim2sim.py --onnx_ext eval/f1_all_e6b_s0/ckpt8k/stream/<...>.stream.onnx --motion_npz data/motions/f1_all_e6b/B3_walk1_weichai_f1_29.npz --out eval/x.npz --json eval/x.json
# 等价验证
python tools/f1_stream_equiv.py --baked_dir eval/f1_all_e6b_s0/ckpt8k --out eval/f1_all_e6b_s0/ckpt8k/stream_equiv.json --rollout
```

实时闭环（`tools/f1_closed_loop.py`，阶段 5）：每 20 ms——(1) 参考源（生成器 / 片段播放器）向 `RefStream` 推入足够帧使 `ready(f)`；(2) `goal = RefStream.goal(f)`；(3) 策略 ONNX 推理；(4) MuJoCo 4 子步；(5) 用机器人状态构造下一观测（`motion_anchor_ori_b` 对 `RefStream` 当前帧的根朝向）。切换参考源时不重置 `RefStream`（同一时间轴持续推帧）也不重置策略观测历史。

## 6. 注意

- 片段切换要**重锚定**：把片段的根位置 xy 与偏航对齐到当前参考根（高度保持），goal 是相对量，重锚定不改变片段内部的 goal，只改变世界轨迹。
- 四元数规范化为 w ≥ 0（`RefStream.append`），与烘入版 `mat_to_quat` 一致；旋转矩阵与 goal 对符号不敏感。
- 实时流保留最近 `maxlen=2000` 帧（40 s）；更早的帧被裁掉，`offset` 记录全局帧号。
