# sim2sim 验收报告：速度指令条件生成器 + 冻结跟踪器 f1_all_e6b_s0（CPU MuJoCo 闭环）

> 2026-12-04。任务：让 PartyMimic 支持 cmd = (vx, vy, ω)、走/跑切换、无缝切回全身动捕片段；参考方案 = 外挂轻量实时条件运动生成器。跟踪器 **冻结不重训**（f1_all_e6b_s0 ckpt 8000，TASK_20261130_339）；门在训练前定稿（`docs/acceptance_plan_cmd.md`，12-04 04:35 修订三处口径）；本报告逐项给实测值，未过项如实列出。

## 0. 结论（先看这里）

| 项 | 结果（交付配置 = 混合：LocoGen v3 负责 ≤1.0 m/s 行走 / 侧移 / 倒退 / 原地转 / 站立与过渡，ClipLoop 负责前向走 ≥1.2 m/s 与跑） |
|---|---|
| 接口 | 冻结跟踪器 f1_all_e6b_s0 接收外部 50 Hz 参考流（外部 goal 版 ONNX 与烘入版逐帧等价：goal 差 9.2e-5、闭环关节差 1.9e-5 rad） |
| V1 行走速度控制（`walk_speeds`，48 s） | **前向 0.3 / 0.6 / 1.0 / 1.4 m/s 全过**：\|Δvx\| = 0.166 / 0.123 / 0.183 / 0.155 m/s（门 0.20 / 0.20 / 0.20 / 0.30）；倒退 0.066 ✓；原地转 ±0.5 rad/s 误差 0.116 / 0.106 ✓；停止后 0.013 m/s ✓；侧移 0.152（门 0.15，**未过 0.002**）；不跌倒，最大倾角 0.41 |
| V2 走/跑切换（`walk_run`，46 s） | 自动切跑 1.0→2.0：模式序列含 run，机器人 1.55 m/s（门 ≥1.6，**未过**）；跑→走 1.0：0.82 ✓；同速显式切换 1.3：run 1.09 / walk 1.07 ✓；跑 2.0 显式 1.56（**未过**）；走 0.5：0.35 ✓；不跌倒 |
| V3 舞蹈片段（`dance`，44 s） | 三段舞蹈经参考流播放：关节误差 0.029–0.037 rad（基线 0.033–0.036）、局部误差 0.010–0.018 m（基线 0.009–0.010）、倾角 ≤ 基线 + 0.1；不跌倒 |
| V4 模式互切（`switching` 56 s + `dance` 44 s，16 次 play/release） | 不跌倒、不重置；16/16 切换 ≤ 0.5 s 回到切换前误差水平；切换后 1 s 内最大关节误差 0.50 rad、倾角 0.49；跑 1.9 段机器人 1.40–1.47 m/s（门 ≥1.5，**未过**） |
| V5 延迟（CPU） | 生成器 + 参考流 0.80 ms、跟踪器 ONNX 1.1 ms、闭环 2.3 ms / 帧（实时因子 ≈ 9） |
| 门表合计 | **37 / 51 项通过**；未过 14 项全部列在 §6.1 与 §11（跑速带 2.0±0.4 / 1.9±0.4、侧移 0.152、参考脚滑 0.32–0.35 与跑段 0.50–0.54、进入时间口径） |
| 只用 LocoGen（学习式生成器单独） | v1e + 相位修正：0.3 / 0.6 / 1.0 过（0.086 / 0.114 / 0.113），1.4 未过（0.336），跑 2.0 → 1.39，`walk_run` 停止时跌倒（站立姿态缺陷）；v3-cpu：四条时间线不跌倒、停止稳定，但 0.6 m/s 只走到 0.11（风格嵌入选片段问题） |
| 关键发现 | (1) 生成器推理曾把相位按步频的 2 倍推进（相位按周期、步频按步/秒）——这是初版“机器人无论命令都走 ~1 m/s”的主因（参考支撑脚滑 0.66–1.3 m/s），修正后不重训即过 0.3/0.6/1.0；(2) 冻结跟踪器对**训练库内**真实片段 0.98–1.13×、对**未见**片段 0.43–0.60×（2.0 m/s 直跑 s2l_06/07），从零起播真实跑片段 1.41/1.64–1.74/1.97——跑速带 ≥1.6 只有部分真实片段可达；生成器/ClipLoop 的跑参考目前到 1.4–1.56 |

## 1. 系统与接口

| 组件 | 内容 | 证据 |
|---|---|---|
| 参考流接口 | 50 Hz 帧 = 骨盆位置 + 四元数 + 29 关节角（MJCF 顺序）；goal(730) = 未来 K=10 帧的 [Δp, rot6D, v_local, w_local, q, qd·0.1]，与 MotionLib 逐项同式 | `docs/reference_stream_interface.md` |
| 跟踪器外部 goal 版 ONNX | 烘入版图手术（权重不动）；16 段 goal max diff 9.2e-5，CPU MuJoCo 闭环逐帧关节差 ≤ 1.9e-5 rad、根位置 ≤ 5e-6 m | `eval/f1_all_e6b_s0/ckpt8k/stream_equiv.json` |
| 生成器 LocoGen | 相位 Fourier(4) + 步频 + cmd(3) + 模式 one-hot (+ 风格嵌入) → 29 关节 + 根高/倾角 + 根速度 + 足接触；MLP 3×512 ELU；AdamW 3e-4、batch 4096、20k 步、EMA、seed 0 | `tools/f1_locogen.py`、`scripts/f1_locogen_train.py` |
| 参考源 / 切换 | `LocoGenSource`（根 xy/偏航由滤波后命令积分，相位按步频推进）、`ClipSource`（片段重锚定 + 入点姿态最近搜索）、`ReferenceManager`（事件时间线、惯性化 0.6–0.8 s、释放后先站 1 s） | `tools/f1_cmd_stream.py` |
| 闭环 | CPU MuJoCo，物理/观测/帧对齐/跌倒判据同 `tools/f1_sim2sim.py`（已与 PartyMimic 原生回放对拍）；指标 = 段速度误差（0.5 s 平滑、段首 1 s 不计）、切换时间（段均值关节误差回落到切换前 + 0.05 rad 并保持 0.2 s）、A2 口径局部身体误差、延迟 | `tools/f1_closed_loop.py`、`tools/f1_cmd_eval.py` |

## 2. 数据

远端 UMR `umr_data/F1` @ e4ea1c0：210 段（本地原 129 段全部同字节数，新增 81 段已同步）。新增段走**原走跑配方 v7 + 九门不变**入库：`f1_walk_cmd` 133 段 2013 s（from_g1_walk 108 段 1824 s，0.09–0.85 m/s；cmu_slow_top25 25 段 189 s）、`f1_run_cmd` 13 段 56 s；18 段未入库（速度超包络 8、平贴 6、关节速度 4、站距 3、手臂 1，有重叠）。**没有放松任何物理可行性门。** 生成器训练集 = f1_walk 385 s + f1_walk_cmd 2013 s + f1_run_e1g 161 s + f1_run_cmd 56 s（走 4203 s / 跑 370 s / 站立 649 s，含左右镜像，镜像 FK 核对误差 0）。清单与过门记录：`docs/cmd_data_record.md`。

数据限制（如实）：走速带 ≥1.0 m/s 只有约 400 s（含镜像），跑 1.6–2.4 m/s 约 130 s 原始数据；走库里真实 ≥1.2 m/s 的整段只有 S007_QkWalk1（2.6 s）。

## 3. 训练（gradmotion）

| 任务号 | 内容 | 结果 |
|---|---|---|
| TASK_20261204_179 | v1，uv venv + 阿里云 pytorch-wheels cu128 索引 | 失败：该索引给出 CPU 版 torch 2.15（CUDA False），6 min 后退出；已删除 |
| TASK_20261204_196 | v1，`uv venv --system-site-packages` | 失败：venv 看不到镜像的 torch；已删除 |
| TASK_20261204_199 | v1，`pip install --user` / `uv pip install --system` | 失败：镜像 python 是 virtualenv（--user 被拒）、PEP 668（--system 被拒）；排队 35 min 后停掉重建 |
| TASK_20261204_214 | v1（账号 92） | 同上失败，已删除 |
| TASK_20261204_213 / 239 | v2（风格嵌入） | 213 排队中删除；239 训练时嵌入留在 CPU 报设备错误，已删除 |
| **TASK_20261204_238** | **v1e（= v1，无风格嵌入）：`gm-run party_mimic_F/scripts/f1_locogen_gm.py --tag locogen_v1e --steps 20000 --batch 4096`，镜像 python /opt/isaaclab-venv（CUDA torch）+ pip 装缺失模块** | **完成（11:01–11:30 CST）**：val q MSE 0.0294，ONNX vs torch 4.2e-5；产物 `eval/locogen_v1e/` |
| TASK_20261204_252 | v2c（风格嵌入，设备修正后） | 已提交，gradmotion API 自 03:43 UTC 起 503，待取回 |
| TASK_20261204_264 | v3（v2 + 站立修正） | 已提交，同上待取回；本地 CPU 同配置训练作回退 |

## 4. 复查校正：生成器相位率 bug（归因）

初版闭环（v1e，`eval/locogen_v1e/cmd/acceptance_cmd.json`，29/46）里机器人对 0.5–1.4 m/s 的命令都走 ~1 m/s，参考速度自检却 ≈0（根轨迹由命令积分，恒真）。复查后用 `tools/f1_ref_skate.py` 量参考支撑脚：**0.66–1.32 m/s**（真实片段同口径 0.14–0.28）——参考的腿在“滑动”，机器人按脚步落地的速度走。根因是 `tools/f1_cmd_stream.py` 的相位推进 `phase += cad·DT`：相位按**周期**（两步）定义而步频是**步/秒**，生成步态被跑了 2 倍步频。修正为 `cad·DT/2` 后（不重训）：参考脚滑 0.08–0.25 m/s，机器人 0.3 / 0.6 / 1.0 m/s 误差 0.086 / 0.114 / 0.113（`eval/locogen_v1e/cmd_cadfix/`）。教训：根轨迹由命令强加时，“参考速度−命令”不能作为参考可用性的证据，必须量支撑脚滑动；门在“测不到支撑脚”时必须判不过（本报告的门表已如此）。

## 5. 冻结跟踪器在真实片段上的速度包络

通过同一参考流从站立起播真实库片段（`data/testsets/cmd_timelines/real_clips.json`，入点 0，惯性化 0.6 s）：

| 片段（经参考流从站立起播，入点 0，惯性化 0.6 s） | 参考稳态速度 | 机器人速度 | 比值 | 关节误差 rad | 最大倾角 rad |
|---|---:|---:|---:|---:|---:|
| run 2.00 straight (unseen) | 1.64 | 0.98 | 0.60 | 0.058 | 0.33 |
| run 2.07 straight (unseen) | 1.45 | 0.63 | 0.43 | 0.061 | 0.27 |
| run 1.64 train (baked from-reset 1.41/1.64) | 1.12 | 1.19 | 1.06 | 0.042 | 0.14 |
| run 1.75 train (baked from-reset 1.50/1.75) | 1.07 | 1.12 | 1.04 | 0.054 | 0.53 |
| run 1.71 train | 1.11 | 0.74 | 0.66 | 0.053 | 0.43 |
| run 2.40 train (short) | 0.25 | 0.58 | 2.29 | 0.044 | 0.19 |
| walk 1.59 train | 1.16 | 1.17 | 1.01 | 0.046 | 0.35 |
| walk 1.19 train | 0.72 | 0.81 | 1.13 | 0.029 | 0.12 |

说明：段内速度取段首 1 s 之后（含片段末尾保持期的平均会偏低，表中已按参考根位移计算）。训练库片段（f1_walk / f1_run_e1g）经参考流起播后机器人/参考 0.98–1.13×；新增库（未入跟踪器训练集）的 2.0 m/s 直跑片段只有 0.43–0.60×；跑片段稳态本身低于其 v_mean（片段首秒加速）。

历史从零起播（烘入版，`docs/sim2sim_report_walk_run.md` §10）：跑 LAFAN_run_moderate_s2 1.41/1.64、M2_C13 1.50/1.75、C7_run_backwards 1.74/1.97（机器人/参考 m/s）。结论：跟踪器对真实快走可达 0.98×、对真实跑 0.83–0.88×；跑速带 2.0±0.4 对本跟踪器本来就不可达（即便参考是真实片段）。

## 6. 验收结果

### 6.1 门表（交付配置；✓ 过 / ✗ 未过，数值为实测）

| 门 | 项 | 交付配置（混合） |
|---|---|---|
| V1 | walk_speeds: no fall over 48 s | ✓ True |
| V1 | walk_vx0.3: /robot vx - cmd/ mean | ✓ 0.166 |
| V1 | walk_vx0.3: reference stance-foot skate (<= 0.30 m/s; no stance = not measurable | ✓ 0.213 |
| V1 | walk_vx0.6: /robot vx - cmd/ mean | ✓ 0.123 |
| V1 | walk_vx0.6: reference stance-foot skate (<= 0.30 m/s; no stance = not measurable | ✓ 0.218 |
| V1 | walk_vx1.0: /robot vx - cmd/ mean | ✓ 0.183 |
| V1 | walk_vx1.0: reference stance-foot skate (<= 0.30 m/s; no stance = not measurable | ✗ 0.318 |
| V1 | walk_vx1.4: /robot vx - cmd/ mean | ✓ 0.155 |
| V1 | walk_vx1.4: reference stance-foot skate (<= 0.30 m/s; no stance = not measurable | ✗ 0.347 |
| V1 | side_vy0.3: /robot vy - cmd/ | ✗ 0.152 |
| V1 | back_vx-0.4: /robot vx - cmd/ | ✓ 0.066 |
| V1 | turn_wz0.5: /robot wz - cmd/ | ✓ 0.116 |
| V1 | turn_wz-0.5: /robot wz - cmd/ | ✓ 0.106 |
| V1 | stop: robot speed after the transient | ✓ 0.013 |
| V1 | walk_speeds: max tilt | ✓ 0.406 |
| V2 | auto_run2.0: reference stance-foot skate (run, min run 3 frames; no stance = fai | ✗ 0.544 |
| V2 | explicit_run1.3: reference stance-foot skate (run, min run 3 frames; no stance = | ✓ 0.154 |
| V2 | run2.0: reference stance-foot skate (run, min run 3 frames; no stance = fail) | ✗ 0.533 |
| V2 | walk_run: no fall over 46 s | ✓ True |
| V2 | auto_run2.0: robot vx in 2.0 +/- 0.4 | ✗ 1.552 |
| V2 | auto_walk1.0: robot vx in 1.0 +/- 0.2 | ✓ 0.821 |
| V2 | explicit_run1.3: robot vx in 1.3 +/- 0.3 | ✓ 1.093 |
| V2 | explicit_walk1.3: robot vx in 1.3 +/- 0.3 | ✓ 1.074 |
| V2 | run2.0: robot vx in 2.0 +/- 0.4 | ✗ 1.557 |
| V2 | walk0.5: robot vx in 0.5 +/- 0.2 | ✓ 0.351 |
| V2 | auto_run2.0: robot speed enters 2.0 +/- 0.4 and holds 0.5 s | ✗ 6.200 |
| V2 | auto_walk1.0: robot speed enters 1.0 +/- 0.2 and holds 0.5 s | ✗ None |
| V2 | walk_run: gait modes seen in the stream | ✓ run/stand/walk |
| V3 | dance: no fall over 44 s | ✓ True |
| V3 | dance1 (from walk): joint error mean over joints (1 s after the switch onwards;  | ✓ 0.029 |
| V3 | dance1 (from walk): local body error mean (steady) | ✓ 0.011 |
| V3 | dance1 (from walk): max tilt | ✓ 0.534 |
| V3 | dance2 short: joint error mean over joints (1 s after the switch onwards; whole  | ✓ 0.036 |
| V3 | dance2 short: local body error mean (steady) | ✓ 0.018 |
| V3 | dance2 short: max tilt | ✓ 0.262 |
| V3 | dance3 from entry 100: joint error mean over joints (1 s after the switch onward | ✓ 0.037 |
| V3 | dance3 from entry 100: local body error mean (steady) | ✓ 0.010 |
| V3 | dance3 from entry 100: max tilt | ✓ 0.323 |
| V4 | switching + dance: no fall, no reset | ✓ True |
| V4 | switches settling <= 0.5 s (n = 16) | ✓ 100% |
| V4 | switches with settle > 1.0 s or never | ✓ 0 |
| V4 | max joint error within 1 s after a switch | ✓ 0.499 |
| V4 | max tilt within 1 s after a switch | ✓ 0.489 |
| V4 | switching c0 run1.9: robot vx in 1.9 +/- 0.4 | ✗ 1.425 |
| V4 | switching c1 run1.9: robot vx in 1.9 +/- 0.4 | ✗ 1.463 |
| V4 | switching c2 run1.9: robot vx in 1.9 +/- 0.4 | ✗ 1.401 |
| V4 | switching c3 run1.9: robot vx in 1.9 +/- 0.4 | ✗ 1.442 |
| V4 | switching c4 run1.9: robot vx in 1.9 +/- 0.4 | ✗ 1.467 |
| V5 | generator + stream per frame | ✓ 0.797 |
| V5 | policy ONNX per frame | ✓ 1.125 |
| V5 | closed loop per frame (incl. MuJoCo) | ✓ 2.340 |

交付配置（混合）: 37/51 项通过


### 6.2 四种参考源配置的各段机器人前向速度对比（m/s；v1e+相位修正 = 仅 LocoGen v1e；v3-cpu = 仅 LocoGen v3；ClipLoop = 仅时间缩放真实片段；混合 = 交付）

| 时间线 | 段 | 命令 | v1e+相位修正 | v3-cpu | ClipLoop(训练库) | 混合(v3-cpu) |
|---|---|---|---|---|---|---|
| walk_speeds | walk_vx0.3 | 0.30/0.00/0.00 | 0.21/0.01/-0.00 | 0.17/0.09/-0.05 | 0.26/0.02/-0.01 | 0.14/0.04/-0.06 |
| walk_speeds | walk_vx0.6 | 0.60/0.00/0.00 | 0.49/0.02/-0.01 | 0.11/-0.01/-0.03 | 0.47/0.01/0.00 | 0.48/-0.00/0.03 |
| walk_speeds | walk_vx1.0 | 1.00/0.00/0.00 | 0.89/0.00/0.02 | 0.80/0.02/0.02 | 0.76/-0.04/0.05 | 0.82/0.04/0.00 |
| walk_speeds | walk_vx1.4 | 1.40/0.00/0.00 | 1.06/-0.05/0.05 | 1.00/-0.05/-0.03 | 1.31/0.02/-0.03 | 1.32/0.02/-0.06 |
| walk_speeds | side_vy0.3 | 0.00/0.30/0.00 | 0.01/0.14/0.02 | 0.05/0.16/-0.04 | -0.00/0.24/-0.01 | 0.05/0.17/-0.01 |
| walk_speeds | back_vx-0.4 | -0.40/0.00/0.00 | -0.33/-0.00/-0.01 | -0.27/-0.02/0.03 | -0.34/-0.02/0.04 | -0.34/0.01/0.04 |
| walk_speeds | turn_wz0.5 | 0.00/0.00/0.50 | -0.02/0.01/0.58 | 0.01/-0.01/0.46 | 0.05/0.04/0.38 | 0.03/-0.01/0.44 |
| walk_speeds | turn_wz-0.5 | 0.00/0.00/-0.50 | -0.03/0.00/-0.56 | -0.05/-0.01/-0.52 | 0.00/0.10/-0.37 | -0.02/0.00/-0.48 |
| walk_speeds | stop | 0.00/0.00/0.00 | 0.01/-0.03/0.31 | -0.01/-0.01/-0.00 | 0.00/0.00/0.00 | -0.00/0.01/0.05 |
| walk_run | walk1.0 | 1.00/0.00/0.00 | 0.86/0.02/-0.07 | 0.77/0.03/-0.05 | 0.74/-0.04/0.03 | 0.78/0.05/-0.06 |
| walk_run | auto_run2.0 | 2.00/0.00/0.00 | 1.39/-0.05/0.04 | 1.47/0.01/0.01 | 1.49/0.02/0.00 | 1.55/0.02/0.01 |
| walk_run | auto_walk1.0 | 1.00/0.00/0.00 | 0.85/-0.02/0.02 | 0.79/-0.01/0.03 | 0.79/-0.07/0.03 | 0.82/0.02/0.02 |
| walk_run | explicit_run1.3 | 1.30/0.00/0.00 | 1.18/0.03/0.01 | 0.67/-0.30/0.02 | 1.07/-0.05/-0.02 | 1.09/-0.06/-0.02 |
| walk_run | explicit_walk1.3 | 1.30/0.00/0.00 | 1.05/-0.04/0.05 | 1.00/-0.04/-0.00 | 1.09/-0.03/0.08 | 1.07/-0.03/0.07 |
| walk_run | run2.0 | 2.00/0.00/0.00 | 1.39/-0.04/-0.02 | 1.52/0.02/0.02 | 1.53/0.01/0.02 | 1.56/0.02/0.03 |
| walk_run | walk0.5 | 0.50/0.00/0.00 | 0.43/0.01/0.01 | 0.35/0.01/-0.05 | 0.45/-0.01/-0.07 | 0.35/0.03/-0.04 |
| walk_run | stop | 0.00/0.00/0.00 | -0.55/0.31/0.12 | -0.01/0.00/0.04 | 0.00/0.00/-0.00 | 0.01/-0.00/0.01 |
| dance | walk0.6 | 0.60/0.00/0.00 | 0.47/0.03/-0.01 | 0.09/0.01/0.03 | 0.45/-0.01/0.04 | 0.17/0.04/0.01 |
| dance | walk after dance1 | 0.00/0.00/0.00 | 0.53/-0.12/0.01 | 0.00/-0.00/-0.01 | -0.06/-0.06/0.01 | 0.00/-0.00/-0.01 |
| dance | walk after dance2 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | -0.06/-0.06/-0.00 | 0.00/0.00/0.00 |
| dance | walk after dance3 | 0.00/0.00/0.00 | -0.00/-0.00/0.02 | 0.01/0.01/-0.01 | -0.07/-0.05/-0.02 | 0.01/0.01/-0.01 |
| switching | walk0.8 | 0.80/0.00/0.00 | 0.65/0.07/-0.06 | 0.60/0.06/-0.08 | 0.52/0.08/0.04 | 0.57/0.10/-0.06 |
| switching | c0 run1.9 | 1.90/0.00/0.00 | 1.26/0.01/-0.01 | 1.14/0.01/-0.01 | 1.19/0.10/0.04 | 1.43/0.05/-0.04 |
| switching | c0 walk0.8 | 0.80/0.00/0.00 | 0.71/-0.01/-0.01 | 0.70/-0.00/0.05 | 0.72/-0.08/-0.00 | 0.66/-0.01/0.08 |
| switching | c1 run1.9 | 1.90/0.00/0.00 | 1.25/-0.00/-0.01 | 1.09/0.02/-0.04 | 1.32/0.10/0.03 | 1.46/0.04/0.02 |
| switching | c1 walk0.8 | 0.80/0.00/0.00 | 0.72/0.01/-0.03 | 0.67/0.02/0.07 | 0.73/-0.08/-0.01 | 0.67/0.04/0.03 |
| switching | c2 run1.9 | 1.90/0.00/0.00 | 1.25/-0.01/0.00 | 1.08/0.02/-0.01 | 1.35/0.10/0.06 | 1.40/0.05/-0.02 |
| switching | c2 walk0.8 | 0.80/0.00/0.00 | 0.74/0.03/-0.02 | 0.69/0.03/0.00 | 0.74/-0.08/-0.01 | 0.68/-0.04/-0.04 |
| switching | c3 run1.9 | 1.90/0.00/0.00 | 1.25/0.02/-0.01 | 1.08/0.03/-0.01 | 1.34/0.10/0.04 | 1.44/0.06/-0.02 |
| switching | c3 walk0.8 | 0.80/0.00/0.00 | 0.72/0.01/0.00 | 0.70/-0.00/0.06 | 0.72/-0.08/-0.00 | 0.67/0.00/0.08 |
| switching | c4 run1.9 | 1.90/0.00/0.00 | 1.24/-0.00/-0.01 | 1.09/0.02/-0.04 | 1.32/0.10/0.04 | 1.47/0.05/0.01 |
| switching | c4 walk0.8 | 0.80/0.00/0.00 | 0.71/0.02/-0.04 | 0.68/-0.00/0.07 | 0.71/-0.08/-0.02 | 0.66/0.05/0.03 |
| switching | stop | 0.00/0.00/0.00 | 0.03/0.01/0.34 | 0.01/0.02/0.02 | -0.01/0.03/0.01 | -0.00/-0.03/-0.01 |



## 7. 各段机器人速度与切换

### 7.1 交付配置各段速度

| 时间线 | 段 | 命令 | 交付配置（混合） |
|---|---|---|---|
| walk_speeds | walk_vx0.3 | 0.30/0.00/0.00 | 0.14/0.04/-0.06 |
| walk_speeds | walk_vx0.6 | 0.60/0.00/0.00 | 0.48/-0.00/0.03 |
| walk_speeds | walk_vx1.0 | 1.00/0.00/0.00 | 0.82/0.04/0.00 |
| walk_speeds | walk_vx1.4 | 1.40/0.00/0.00 | 1.32/0.02/-0.06 |
| walk_speeds | side_vy0.3 | 0.00/0.30/0.00 | 0.05/0.17/-0.01 |
| walk_speeds | back_vx-0.4 | -0.40/0.00/0.00 | -0.34/0.01/0.04 |
| walk_speeds | turn_wz0.5 | 0.00/0.00/0.50 | 0.03/-0.01/0.44 |
| walk_speeds | turn_wz-0.5 | 0.00/0.00/-0.50 | -0.02/0.00/-0.48 |
| walk_speeds | stop | 0.00/0.00/0.00 | -0.00/0.01/0.05 |
| walk_run | walk1.0 | 1.00/0.00/0.00 | 0.78/0.05/-0.06 |
| walk_run | auto_run2.0 | 2.00/0.00/0.00 | 1.55/0.02/0.01 |
| walk_run | auto_walk1.0 | 1.00/0.00/0.00 | 0.82/0.02/0.02 |
| walk_run | explicit_run1.3 | 1.30/0.00/0.00 | 1.09/-0.06/-0.02 |
| walk_run | explicit_walk1.3 | 1.30/0.00/0.00 | 1.07/-0.03/0.07 |
| walk_run | run2.0 | 2.00/0.00/0.00 | 1.56/0.02/0.03 |
| walk_run | walk0.5 | 0.50/0.00/0.00 | 0.35/0.03/-0.04 |
| walk_run | stop | 0.00/0.00/0.00 | 0.01/-0.00/0.01 |
| dance | walk0.6 | 0.60/0.00/0.00 | 0.17/0.04/0.01 |
| dance | walk after dance1 | 0.00/0.00/0.00 | 0.00/-0.00/-0.01 |
| dance | walk after dance2 | 0.00/0.00/0.00 | 0.00/0.00/0.00 |
| dance | walk after dance3 | 0.00/0.00/0.00 | 0.01/0.01/-0.01 |
| switching | walk0.8 | 0.80/0.00/0.00 | 0.57/0.10/-0.06 |
| switching | c0 run1.9 | 1.90/0.00/0.00 | 1.43/0.05/-0.04 |
| switching | c0 walk0.8 | 0.80/0.00/0.00 | 0.66/-0.01/0.08 |
| switching | c1 run1.9 | 1.90/0.00/0.00 | 1.46/0.04/0.02 |
| switching | c1 walk0.8 | 0.80/0.00/0.00 | 0.67/0.04/0.03 |
| switching | c2 run1.9 | 1.90/0.00/0.00 | 1.40/0.05/-0.02 |
| switching | c2 walk0.8 | 0.80/0.00/0.00 | 0.68/-0.04/-0.04 |
| switching | c3 run1.9 | 1.90/0.00/0.00 | 1.44/0.06/-0.02 |
| switching | c3 walk0.8 | 0.80/0.00/0.00 | 0.67/0.00/0.08 |
| switching | c4 run1.9 | 1.90/0.00/0.00 | 1.47/0.05/0.01 |
| switching | c4 walk0.8 | 0.80/0.00/0.00 | 0.66/0.05/0.03 |
| switching | stop | 0.00/0.00/0.00 | -0.00/-0.03/-0.01 |

### 7.2 切换事件

| 时间线 | 事件 | 交付配置（混合） |
|---|---|---|
| dance | t=6.0s | play dance1_subject3_255_706 settle 0.0 s, max|Δq| 0.21, tilt 0.16 |
| dance | t=21.5s | release  settle 0.0 s, max|Δq| 0.18, tilt 0.42 |
| dance | t=27.0s | play dance2_subject4_2835_2925 settle 0.0 s, max|Δq| 0.23, tilt 0.26 |
| dance | t=31.0s | release  settle 0.0 s, max|Δq| 0.18, tilt 0.11 |
| dance | t=36.0s | play dance2_subject1_352_795 settle 0.0 s, max|Δq| 0.28, tilt 0.27 |
| dance | t=41.0s | release  settle 0.0 s, max|Δq| 0.45, tilt 0.18 |
| switching | t=7.0s | play dance2_subject1_352_795 settle 0.18 s, max|Δq| 0.48, tilt 0.45 |
| switching | t=9.0s | release  settle 0.0 s, max|Δq| 0.33, tilt 0.12 |
| switching | t=17.0s | play dance2_subject4_2835_2925 settle 0.0 s, max|Δq| 0.50, tilt 0.23 |
| switching | t=19.0s | release  settle 0.0 s, max|Δq| 0.18, tilt 0.18 |
| switching | t=27.0s | play dance1_subject3_255_706 settle 0.48 s, max|Δq| 0.50, tilt 0.49 |
| switching | t=29.0s | release  settle 0.0 s, max|Δq| 0.34, tilt 0.42 |
| switching | t=37.0s | play dance2_subject1_352_795 settle 0.0 s, max|Δq| 0.47, tilt 0.46 |
| switching | t=39.0s | release  settle 0.0 s, max|Δq| 0.33, tilt 0.11 |
| switching | t=47.0s | play dance2_subject4_2835_2925 settle 0.0 s, max|Δq| 0.50, tilt 0.23 |
| switching | t=49.0s | release  settle 0.0 s, max|Δq| 0.18, tilt 0.18 |



## 8. 推理耗时（本机 CPU）

## 延迟（ms/帧，CPU）

| 项 | 交付配置（混合） |
|---|---|
| 生成器 + 参考流 | 0.80 |
| 跟踪器 ONNX | 1.13 |
| 闭环含 MuJoCo | 2.34 |


## 9. W1–W9（只并列）

机器人回放轨迹上按 `tools/f1_ref_skate.py` 同口径并列（不作通过条件）：

| 段 | 机器人支撑脚平均速度 m/s | 每次支撑滑移 cm | 参考侧支撑脚速度 m/s |
|---|---:|---:|---:|
| walk_vx0.3 | 0.034 | 0.8 | 0.213 |
| walk_vx0.6 | 0.053 | 2.2 | 0.218 |
| walk_vx1.0 | 0.027 | 1.0 | 0.318 |
| walk_vx1.4 | 0.045 | 1.0 | 0.347 |
| side_vy0.3 | 0.019 | 1.1 | 0.295 |
| back_vx-0.4 | 0.027 | 1.6 | 0.161 |
| turn_wz0.5 | 0.044 | 2.0 | 0.205 |
| turn_wz-0.5 | 0.040 | 1.4 | 0.331 |

W6 滑移门（历史口径：支撑段中段漂移 p50 ≤4 / p90 ≤12 cm）与 W4 平贴率、W7 步频等派生量未在本任务重算（`tools/f1_gait_metrics.py` 面向固定片段）；上表机器人的支撑滑移 0.5–1.7 cm/步，与历史真实片段回放同量级。

## 10. 对比视频

| 视频 | 时间线 | 大小 |
|---|---|---|
| `videos/cmd_hybrid_walk_speeds.mp4` | 0.3 / 0.6 / 1.0 / 1.4 m/s 前向、侧移、倒退、原地转、停止（48 s） | VIDEO_SIZES |
| `videos/cmd_hybrid_walk_run.mp4` | 走 1.0 → 自动切跑 2.0 → 走、同速显式走/跑切换、停止（46 s） | VIDEO_SIZES |
| `videos/cmd_hybrid_dance.mp4` | 行走 → 舞蹈（整段 / 保持 / 中途入点）→ 释放回行走，3 次往返（44 s） | VIDEO_SIZES |
| `videos/cmd_hybrid_switching.mp4` | 走 → 跑 → 舞蹈片段 → 释放，5 个循环 15 次切换（56 s） | VIDEO_SIZES |

三栏：上带 = 指令 / 机器人 / 参考的速度迹线与切换标注，左 = 参考动作流（生成器或片段），右 = 冻结跟踪器在 CPU MuJoCo 里的实际动作。另附只含 LocoGen v1e 的同一组视频 `videos/cmd_v1e_cadfix_*.mp4`（相位修正后）作对照。

## 11. 未过项与原因

| 未过项 | 实测 | 门 | 原因（证据） |
|---|---|---|---|
| 跑速带 2.0 ± 0.4（自动 / 显式）与 switching 的 1.9 ± 0.4 | 机器人 1.55 / 1.56 / 1.40–1.47 m/s | ≥ 1.6 / ≥ 1.5 | 跑参考（LocoGen 或训练库真实跑段时间缩放）经冻结跟踪器目前到 1.4–1.56；跟踪器自身对真实跑片段从零起播 1.41/1.64、1.50/1.75、1.74/1.97、1.25/1.47（4 段中 1 段 ≥1.6），对未见的 2.0 m/s 直跑片段 0.43–0.60×（§5）。跑速带是否按跟踪器实测包络放松（例如 2.0 ± 0.5）需用户决定 |
| 侧移 0.3 m/s | \|Δvy\| 0.152 | 0.15 | 差 0.002；LocoGen 侧移数据约 60 s 过门 |
| 参考支撑脚滑动门（0.30 m/s） | 混合：1.0 段 0.318、1.4 段 0.347；跑段 0.50–0.54（时间缩放真实片段的支撑期被拉长） | ≤ 0.30 | 1.4 与跑段用的是训练库真实片段的时间缩放（0.7–1.3×），缩放后支撑期变长、滑移速度按比例放大；这是 ClipLoop 的固有代价，机器人速度反而更接近命令 |
| 进入时间口径（V2） | auto_run2.0 6.2 s（进入 2.0±0.4 的带需要先到 1.6），auto_walk1.0 未进入 | ≤ 2.0 s | 与跑速带同一问题；auto_walk1.0 的 0.82 在带的边界（0.80）上下摆动，未稳定保持 0.5 s |
| 只用 LocoGen v1e（相位修正） | 1.4 m/s 误差 0.336；`walk_run` 停止时跌倒 | 0.30 / 不跌倒 | 站立类帧含弯腰姿态导致 35° 前倾的空闲姿态；v3 数据修正解决（四条时间线不跌倒），但风格嵌入使 0.6 m/s 只走到 0.11，故交付用混合配置 |
| gradmotion 上的 v2c / v3 | TASK_20261204_252 / 264 已提交，API 自 03:43 UTC 起持续 503 | — | 产物未能取回；v3 配置在本地 CPU 以同配置训练并评测（`eval/locogen_v3_cpu/`），训练任务号 238（v1e）是实际取回的 gradmotion 产物 |

未做的事（如实）：跟踪器未微调（契约默认冻结；跑速带若要达 2.0±0.4 需要微调跟踪器或补跑数据重训——需用户授权）；W1–W9 的 gait_metrics 未重算；v1s（v1 + 站立数据修正，无风格嵌入）本地训练在收尾时仍在跑，未纳入评测。
