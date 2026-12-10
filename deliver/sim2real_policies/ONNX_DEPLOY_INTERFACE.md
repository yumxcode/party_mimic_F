# PartyMimic F1 部署用 ONNX（deploy 布局）接口说明

三个策略各一个 ONNX，由上游 `tools/export_deploy_onnx.py`（PartyMimic 8ee9894）从同目录的 `.pt` 导出；图内重建训练时的观测与目标编码，**参考动作作为输入端口**（不是烘焙进图），真机可跑任意 50 Hz 参考片段。同目录 `.yaml` 是上游 sim2real 控制器的部署配置（kp/kd/q0/action_scale/关节顺序，已与 `src/partymimic/f1/f1_constants.py` 逐项核对一致），`.check.npz` 是一组输入 + torch 输出，可用于真机侧冒烟测试。

| 目录 | ONNX | checkpoint | hist H | goal K | 判定（CPU MuJoCo） |
|---|---|---|---|---|---|
| `f1_all_s0/` | `f1_all_s0_ckpt_008000_deploy.onnx`（36.5 MB） | TASK_20261130_129 ckpt 8000 | 10 | 10 | 舞蹈 4/4、走 2/6、跑 0/6 |
| `f1_all_e6b_s0/` | `f1_all_e6b_s0_ckpt_008000_deploy.onnx` | TASK_20261130_339 ckpt 8000 | 10 | 10 | 舞蹈 4/4、走 2/6、跑 0/6 |
| `f1_dance_v6b_s0/` | `f1_dance_v6b_s0_last_deploy.onnx` | TASK_20261128_111 last.pt | 10 | 10 | 舞蹈 4/4 |
| **`f1_dance_dr_v1_a50_s0_ucloud/`** | `f1_dance_dr_v1_a50_s0_ucloud_deploy.onnx`（35 MB） | ucloud 12k it last.pt（dr_v1 + 踝 x0.5） | 10 | 10 | 选定舞蹈 249/249 成功；com_lean 249/249 成功，pitch_rel 1.52° |
| `f1_dance_dr_v3_a50_s0_ucloud/` | `f1_dance_dr_v3_a50_s0_ucloud_deploy.onnx`（35 MB） | ucloud 12k it last.pt（dr_v3 + 踝 x0.5） | 10 | 10 | 候选：dance1 单撑 −9.6 %、全身 0.56–2.6 cm 完成，3.2 cm 跌倒；选定舞蹈全跌倒 |
| `f1_dance_dr_v1_s0_ucloud/` | `f1_dance_dr_v1_s0_ucloud_deploy.onnx`（35 MB） | ucloud 12k it last.pt（dr_v1 + 踝 x1.0） | 10 | 10 | 对照：com_lean 跌倒 74/249，pitch_rel 10.96° |

**不含最终候选 E11a `f1_all_wd_h20_s0`（H = 20）**；若要导出它，拉下 TASK_20261202_053 的 `ckpt_010000.pt` 用同一条命令即可（H 从 checkpoint 读）。

## 1. 图接口（float32，无 batch 维，J = 29，H = 10，K = 10，50 Hz）

| 输入 | 形状 | 内容 |
|---|---|---|
| `proprio` | `[930]` = H×93 | 每个历史步（最旧在前）：`q − q0`（29）、`qd`（29）、**根角速度（体坐标系，陀螺）**（3）、**重力方向 `−R[2,:]`**（3）、上一拍动作（29） |
| `root_quat_hist` | `[80]` = H×8 | 每个历史步：**机器人根四元数 wxyz（运动系）**（4）、该步对应参考帧的根四元数 wxyz（4）；图内算 `6D(R_robotᵀ R_ref)` |
| `ref_joint_pos` | `[348]` = (K+2)×29 | 参考关节角，帧 f…f+K+1（超出片段末帧时取末帧） |
| `ref_root` | `[84]` = (K+2)×7 | 参考根位置 xyz + 四元数 wxyz，帧 f…f+K+1（同上钳位） |
| 输出 `action` | `[29]` | 关节目标 = `q0 + action_scale · action`，训练 PD 增益（见 yaml），20 ms 保持 |

**没有的输入**：根线速度、根位置、足底接触、加速度计。唯一依赖全局位姿的量是参考根位置——它来自动作文件，不来自机器人；机器人侧只需关节编码器 + 陀螺 + 姿态（含 yaw）。

## 2. 机器人侧每拍流程（参考实现 `tools/f1_deploy_inputs.py`，纯 numpy）

```python
dep = DeployInputs(motion_npz, q0, history=10, goal_frames=10)   # 参考必须是 50 Hz 的 PartyMimic npz
dep.reset(q, qd, w_b, quat_wxyz)        # 上电：两段历史都填第一帧观测，a_prev = 0，帧 0
loop @ 50 Hz:
    a = sess.run(["action"], dep.inputs())[0]
    command = q0 + action_scale * a      # PD 目标
    dep.act(a)                           # a_prev = a，帧 +1
    ... 执行 20 ms，读传感器 ...
    dep.observe(q, qd, w_b, quat_wxyz)   # 当前帧的观测进入历史
```

- `quat_wxyz`：机器人根姿态估计，**在运动系中表达**。运动系在上电时定义：机器人摆到参考第 0 帧的姿态（此时相对姿态 = 单位），之后姿态估计器的 yaw 漂移会直接进入 `6D(R_robotᵀ R_ref)`。
- `w_b`：陀螺原始量（体坐标系）；训练时它带 ±0.2 rad/s 的逐步均匀噪声、重力方向 ±0.05、相对姿态 ±0.05、关节零偏 ±0.01 rad，**没有**零偏 / 安装倾斜 / 延迟建模（上游 `SensingCfg` 默认，F1 未开 `ImuCfg`）——上电静止标零偏仍有必要。
- `tools/f1_deploy_check.py` 用同一个类驱动 CPU MuJoCo 回放并通过了下面的全部验证，所以这份实现就是真机该做的事。

## 3. 验证记录（2026-12-02，本机 Mac，torch 2.9.0 / onnxruntime 1.32.0 / mujoco 3.3.7）

| 层级 | 结果 |
|---|---|
| 导出器自检（训练库片段，随机 proprio，20 帧） | 图内目标 vs `MotionLib.goal` 最大差 9.8e-6；整图 vs 训练策略 1.4e-6 |
| onnxruntime vs torch（`.check.npz` 输入） | 三者最大差 9.5e-7 / 1.2e-6 / 1.9e-6 |
| 预注册验收全量重跑（36 段：舞蹈 4×3、走 6×2、跑 6×2） | **33 段通过/失败门集合、帧数、跌倒与原烘焙 ONNX 记录完全一致**；走段 body 误差差 ≤0.1 mm、关节差 ≤1e-4 rad，舞蹈段 ≤0.3 mm |
| 3 段差异（均已归因） | ① B9 转向：门集合相同（W6），只是录制时参考文件 251 帧、现在 252 帧；②③ e6b 的 C7 倒退跑 / M2_C13 转向跑：末尾 11 帧效应（见 §4），其中 M2_C13 本机烘焙 ONNX 回放 19.38 mm 与录制 19.43 mm 一致，排除物理引擎版本因素 |
| 推理耗时 | CPU 单次 0.71 ms（M1 Max），控制周期 20 ms |

记录：`eval/<model>/deploy_onnx/{walk,run,dance}/acceptance.{json,md}`。

## 4. 已知限制：片段末尾 K+1 = 11 帧（0.22 s）

训练时目标里的参考速度（根线速度 / 角速度 / 关节速度）由 `MotionLib` 在整段上求中心差分、末帧用单侧差分，并对超出末帧的目标帧保留末帧速度。部署图只能看到 f…f+K+1 这 12 帧（超界钳位到末帧），所以 **f ≥ T−K−1 起图内速度变为末帧单侧差分的一半或 0**，与训练语义不同。实测（e6b，M2_C13）：同一机器人状态下烘焙图与部署图的动作在前 143/154 帧一致到 3.8e-6，从第 143 帧（= T−11）起差到 2.3。影响只在最后 0.2 s：舞蹈/行走段门结果不变，两段跑步段的末尾步态计数受影响。

处理建议（任选）：(a) 参考末尾追加 ≥ K+2 帧静止帧（复制末帧），让"参考停止"在图内自洽——适合以站姿结束的片段；(b) 播放截止在第 T−K−1 帧；(c) 需要精确训练语义时用逐片段烘焙 ONNX（`pm_src/tools/export_onnx.py --robot f1 --ckpt <pt> --motion <npz> --out <onnx>`，输入 `obs_history (1,H,99)` + `time_step`，参考烘焙在图内）。

## 5. 复现导出

```bash
# 上游源码按固定提交取（仓库 425 MB 含 checkpoint，git fetch 很慢）：python3 work/pm_fetch_src.py 8ee98945… pm_src
# 再把 src/partymimic/f1 复制进 pm_src/src/partymimic/f1，pm_src/{assets,data} 软链到仓库，python3 tools/patch_partymimic.py pm_src
PYTHONPATH=pm_src/src:work/pm_stub work/venv_export/bin/python pm_src/tools/export_deploy_onnx.py \
    deliver/sim2real_policies/f1_all_s0/f1_all_s0_ckpt_008000.pt  <out>_deploy.onnx      # 同时写 .yaml / .check.npz
work/venv_export/bin/python tools/f1_acceptance_walk_run.py --deploy_onnx <out>_deploy.onnx --plan docs/walk_run_accept_clips.json \
    --skill walk --ref_dir data/testsets/f1_walk_accept --ref_dir data/testsets/f1_walk_holdout --out <dir>
work/venv_export/bin/python tools/f1_acceptance.py --deploy_onnx <out>_deploy.onnx --out <dir>
```
`work/pm_stub/mjlab/` 是为无 mjlab / CUDA 的机器准备的最小替身（只有数据类，不含仿真）。
