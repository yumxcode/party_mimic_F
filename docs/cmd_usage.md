# 用法：速度指令 + 走/跑切换 + 动捕片段无缝切换（LocoGen + 冻结跟踪器）

> 2026-12-04。跟踪器 `f1_all_e6b_s0` ckpt 8000 不重训；上层是外挂的轻量实时条件运动生成器 `LocoGen`（相位/步频/命令/模式条件的 MLP，~0.5 M 参数，ONNX，CPU 单帧 < 1 ms），通过 50 Hz 参考流接口（`docs/reference_stream_interface.md`）驱动跟踪器。

## 1. 组件

| 组件 | 文件 | 说明 |
|---|---|---|
| 跟踪器（外部 goal 版） | `eval/f1_all_e6b_s0/ckpt8k/stream/*.stream.onnx` | 由烘入版图手术得到，权重与烘入版逐位相同（`tools/f1_export_stream_onnx.py`）；输入 `obs_history(1,10,99)` + `goal(1,730)` |
| 生成器 | `eval/<tag>/locogen.onnx` + `.json` | `tools/f1_locogen.py`：输入相位 Fourier(4) + 步频 + cmd(vx,vy,ω) + 模式 one-hot（+ 风格嵌入）；输出 29 关节角、根高/倾角、根速度、足接触概率；`.json` 含步频表与风格表 |
| 参考流 | `tools/f1_ref_stream.py` | `RefStream`：50 Hz 帧（骨盆位置/四元数 + 29 关节角）→ MotionLib 同款 goal 特征（730 维） |
| 参考源与切换 | `tools/f1_cmd_stream.py`、`tools/f1_cliploop_source.py` | `LocoGenSource`（生成器：根轨迹由命令给定，相位按步频/2 推进）、`ClipLoopSource`（在跟踪器训练库片段中按命令选最近片段、时间缩放 0.7–1.3×、循环重锚定）、`HybridSource`（**交付配置**：前向走 ≥1.2 m/s 与跑用 ClipLoop，其余用 LocoGen v1s）、`ClipSource`（片段重锚定播放）、`ReferenceManager`（事件时间线 + 惯性化切换 + 释放后先站 1 s） |
| 闭环 | `tools/f1_closed_loop.py` | CPU MuJoCo，物理/观测/帧对齐同 `tools/f1_sim2sim.py`，输出回放 npz + 段/切换指标 json |
| 验收 | `tools/f1_cmd_eval.py` + `data/testsets/cmd_timelines/*.json` | 4 条时间线，门表 `docs/acceptance_plan_cmd.md` |
| 视频 | `tools/f1_cmd_video.py` | 指令｜参考｜策略三栏 |

## 2. 命令与模式

- `cmd = (vx, vy, ω)`：骨盆偏航系下的目标水平速度（m/s）与偏航角速度（rad/s），经加速度限幅（1.0 / 0.8 m/s²、2.0 rad/s²）后使用。
- `mode`：`walk` / `run`（显式）或 `auto`（按速度自动：|v| ≥ 1.5 → run，|v| ≤ 1.2 → walk，中间保持）；速度 < 0.15 m/s 且 |ω| < 0.25 rad/s 时自动进入 `stand`（站立，命令置零）。
- 走/跑切换：显式 one-hot + 按速度自动两种都支持；相位以左脚触地为 0 连续推进，步频按训练集步频表随模式/速度变化（0.5 s 内过渡），模式切换经惯性化（0.6 s）。
- 速度范围（F1 包络）：走 0.15–1.6 m/s，跑 1.2–2.4 m/s；≥3.0 不可行。

## 3. 时间线（事件）

```json
{"duration": 48, "events": [
  {"t": 1.0,  "cmd": [0.3, 0, 0], "mode": "auto", "label": "walk_vx0.3"},
  {"t": 7.0,  "cmd": [1.4, 0, 0], "label": "walk_vx1.4"},
  {"t": 7.0,  "cmd": [2.0, 0, 0], "mode": "run", "label": "run"},
  {"t": 12.0, "play": "dance1_subject3_255_706", "dir": "data/motions/f1", "entry": "best", "blend": 0.8, "label": "dance"},
  {"t": 27.0, "release": true, "settle": 1.0, "blend": 0.8},
  {"t": 27.0, "cmd": [0.6, 0, 0], "mode": "auto", "label": "walk after dance"}
]}
```

- `cmd` / `mode`：生成器命令；`label`：指标分段名。
- `play`：切到动捕片段（PartyMimic npz，50 Hz）：`entry` 为入点帧号或 `"best"`（与当前姿态关节距离最小的帧）；片段根位姿重锚定到当前参考根（xy + 偏向）；`blend` 为惯性化时长（s）；`hold` 为 true 时播完保持末帧直到释放。
- `release`：回到生成器；`settle`：先站立若干秒再执行后续命令；相位由当前姿态在 24 个相位中搜索最近者初始化。

## 4. 运行

```bash
# 一条时间线的闭环（CPU，~2 ms/帧）——交付配置（混合）
python tools/f1_closed_loop.py \
  --policy eval/f1_all_e6b_s0/ckpt8k/stream/f1_all_e6b_s0_ckpt8k_B3_walk1_weichai_f1_29.stream.onnx \
  --generator eval/locogen_v1s/locogen.onnx --generator_mode hybrid \
  --timeline data/testsets/cmd_timelines/walk_speeds.json --out eval/cmd/walk_speeds.npz --json eval/cmd/walk_speeds.json
# 只用学习式生成器（同样 37/51）：--generator_mode locogen --generator eval/locogen_v1s/locogen.onnx；只用时间缩放真实片段：--generator_mode cliploop
# 四条验收时间线 + 门表
python tools/f1_cmd_eval.py --policy <stream.onnx> --generator <locogen.onnx> --out_dir eval/cmd --generator_mode hybrid
# 对比视频（指令｜参考｜策略）
python tools/f1_cmd_video.py --rollout eval/cmd/walk_speeds.npz --json eval/cmd/walk_speeds.json --out videos/cmd_walk_speeds.mp4
```

实时部署时的接法：每 20 ms——(1) 生成器前推 1 帧（参考流需领先机器人 K+1 = 11 帧）；(2) `goal = RefStream.goal(f)`；(3) 策略 ONNX；(4) PD + 物理；(5) 用机器人状态与参考流当前帧的根朝向构造下一观测。切换参考源时不重置参考流与观测历史。

## 5. 训练生成器

```bash
# 本地 CPU 冒烟 / gradmotion（gm-run party_mimic_F/scripts/f1_locogen_gm.py --tag <tag> --steps 20000 --batch 4096 --style_dim 16 ...）
python tools/f1_cmd_dataset.py --libs walk=data/motions/f1_walk,data/motions/f1_walk_cmd run=data/motions/f1_run_e1g,data/motions/f1_run_cmd \
    --out work/locogen/dataset.npz --mirror --stand_pitch_max 15 --zero_stand_cmd
python scripts/f1_locogen_train.py --dataset work/locogen/dataset.npz --out_dir output/locogen --steps 20000 --batch 4096 --style_dim 16
```

数据：过九门的走/跑动作库（`docs/cmd_data_record.md`），逐帧标签：相位（足触地）、步频、命令（1 s 平滑根速度）、模式；镜像增强（FK 核对）。损失：关节角、根高/倾角、根速度、足接触 BCE、FK 脚位置、支撑脚世界速度。
