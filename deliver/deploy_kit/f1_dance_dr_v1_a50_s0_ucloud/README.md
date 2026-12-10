# f1_dance_dr_v1_a50_s0_ucloud — sim2real DR + ankle action_scale x0.5 (deploy package)

**交付策略**（2026-12-10，ucloud 训练；gradmotion 不可用）。49 段 v6 舞蹈库，dr_v1 领域随机化，
踝 action_scale 从基线的 1.0078 / 1.2133 rad 缩到 **0.5039 / 0.6067 rad**（x0.5），12k it / 4096 envs /
seed 0，上游 PartyMimic `8ee9894`。部署接口与现有 `f1_dance_v6b_s0` 完全一致（外部参考 deploy 布局）。

## 文件

| 文件 | 内容 |
|---|---|
| `f1_dance_dr_v1_a50_s0_ucloud_deploy.onnx`（35 MB） | 部署图：`proprio [930]`、`root_quat_hist [80]`、`ref_joint_pos [348]`、`ref_root [84]` → `action [29]`（float32，无 batch 维，H=10，K=10，50 Hz） |
| `f1_dance_dr_v1_a50_s0_ucloud_deploy.yaml` | 关节顺序、`default_joint_pos`、`action_scale`（踝 0.5039/0.6067）、kp/kd、tracked bodies；与 `src/partymimic/f1/f1_constants.py` 逐项一致 |
| `f1_dance_dr_v1_a50_s0_ucloud_deploy.check.npz` | 一组输入 + torch 输出，真机侧冒烟测试用 |
| `reference/dance2_subject4_6300_6450.npz` | 选定舞蹈参考（50 Hz PartyMimic npz，249 帧 / 4.98 s） |
| `manifest.json` / `manifest.csv` | 片段与回放指标 |

## Checkpoint

`eval/f1_dance_dr_v1_a50_s0_ucloud/last.pt`（135,278,337 B，md5 `ecc0529a02cfe7c5d75b89f45a774fc9`，12k it / 4096 envs / seed 0）。
`.pt` 被 `.gitignore` 忽略且 >5 MB，未入 git；本地与 ucloud `/root/ucloud-tmp/sim2real_out/` 各一份。详见
`eval/f1_dance_dr_v1_a50_s0_ucloud/CHECKPOINT.md`。

## 接口（与现有部署一致）

* 输入：`proprio`（H×93：q−q0、qd、根角速度、重力方向、上一拍动作）、`root_quat_hist`（H×8：机器人根四元数 +
  参考根四元数）、`ref_joint_pos`（(K+2)×29，帧 f…f+K+1）、`ref_root`（(K+2)×7）。
* 输出：`action [29]`；关节目标 = `q0 + action_scale · action`；PD 增益取 yaml；20 ms 保持。
* 参考动作是**输入端口**，不是烘焙进图；机器人侧只需关节编码器 + 陀螺 + 姿态（含 yaw）。
* 逐拍流程见 `deliver/sim2real_policies/ONNX_DEPLOY_INTERFACE.md` §2 与 `tools/f1_deploy_inputs.py`。

## 选定舞蹈

`dance2_subject4_6300_6450`：4.98 s，10 个步伐，单脚支撑 70.7 %，真实腾空 1.6 %，jerk RMS 405 rad/s³，
峰值关节速度 11.7 rad/s，上身关节速度能量 3.89 rad²/s²、总活动范围 13.7 rad；九门全过
（`docs/retarget_gate_table.md`：平贴 100/98.3 %，内收 0 %，手臂 PASS）。选择脚本 `tools/f1_dance_select.py`
（49 段按“平缓 + 上身表现 + 脚步”排序，该段第 1）。

## 验证（CPU MuJoCo，ucloud）

| 项 | 值 |
|---|---|
| deploy 图回放（`tools/f1_deploy_check.py`，`--ankle_scale_mult 0.5`） | **成功 249/249**；joint_err **0.0444 rad**，body_err_local **14.3 mm**，min_base_z 0.536 m |
| baked ONNX nominal（`tools/f1_sim2real_metrics.py`） | joint_err 0.0445 rad；踝误差 0.0578 rad；踝力矩 8.26 N·m；wy_std 0.515；pitch_rel 0.35°；com_x_rel −0.99 cm |
| com_lean（com_body 局部 −3 cm ⇒ 全身 CoM ≈−0.56 cm；用户全身 +2.6–3.2 cm 未覆盖） | **成功 249/249**；整段 pitch_rel **1.52°**（腾空 2.65°、单撑 0.88°、双撑 3.79°；旧策略 7.58°，跌倒于 74 帧）；com_x_rel **−0.82 cm**（旧 +6.81 cm）；代价：joint_err 0.1038、wy_std_all 1.334（nominal 0.0445/0.515）。全身等效扫描 1.5/2.6/3.2 cm 下分别跌倒 125/80/87 帧 |
| real_proxy（噪声/延迟/倾斜 + CoM + 接触/执行器扰动） | 仍在 62/249 帧跌倒（旧 51–66）；观测延迟未训练，见“未解决” |

训练侧：12k it 时 sim_r 0.8125、term_frac 0、ep_len 106.3（基线 12k：0.8213 / 0 / 103.1）；
`eval/f1_dance_dr_v1_a50_s0_ucloud/train_log.csv`。

## 未解决 / 待真机确认

* 观测延迟没有单独训练：上游 `train.py` 的采集 CUDA 图断言禁用了 stateful 观测链；动作用 1–4 子步（5–20 ms，
  基线默认）指令延迟与观测噪声代替。real_proxy 的 0–1 步观测延迟仍会导致跌倒。
* 双撑总 wy_std 只从 0.390 降到 0.374（−4 %）；4 Hz 频带在该片段**不可判定**：双撑是 10/12 段 ≤0.2 s 碎片，
  3–5 Hz 带内仅 1 个 FFT bin，拼接带通的 −61 % 是分段伪影，连续带通只有 −4.5 %。gap #2 在 sim2sim 中基本未动；
  真机 0.41 vs MuJoCo 0.25 的口径尚未用真机数据对齐（窗口/滤波未给）。
* **用户量级 CoM 未覆盖（gap #3 未解决）**：com_lean 的局部 −3 cm 只是全身 −0.56 cm；训练 DR 的 com_range
  局部 ±4 cm ⇒ 全身 ±0.75 cm。全身等效扫描 0.56/1.5/2.6/3.2 cm：选定舞蹈 x0.5 在 1.5/2.6/3.2 cm 分别跌倒
  125/80/87 帧；部署旧参考 x0.5 在 0.56/1.5 cm 跌倒 596/598，2.6/3.2 cm 反而完成（非单调、片段相关）。
  **dr_v2 阴性结果（2026-12-11）**：把 com_range 拉到 ±0.17 m（全身 ±3.2 cm）重训 12k it（踝 x0.5）后
  nominal 单撑踝误差 0.0582→0.0616（+5.8 %）、joint_err 0.0445→0.0521，全身 0.56–3.2 cm 扫描全跌倒；
  该方案证伪，不进入交付包。
  **dr_v3 躯干 payload 已走完（2026-12-11）**：≤6 kg、局部 x ±0.21 m ⇒ 全身 ±3.3 cm，踝 x0.5，12k it；
  dance1 单撑踝误差 0.0357（旧 0.0395，−9.6 %）、力矩 6.76（−4.4 %），全身 0.56/1.5/2.6 cm 完成 750，
  3.2 cm 跌倒 635；选定舞蹈 0.56–3.2 cm 全部跌倒。候选包
  `deliver/deploy_kit/f1_dance_dr_v3_a50_s0_ucloud/`（不替换主交付）。
  **dr_v1_delay 观测延迟已训练**（eager 采集 12k it）：dance1 单撑 0.0377（−4.6 %），但 real_proxy d=1
  仍跌倒 53/93 vs 62/76；延迟不是唯一限制，不进入交付包。
  gap #3 仍 **blocked**：需确认 CoM_x 定义与部署目标（dance1 上 dr_v3 覆盖到 2.6 cm；选定舞蹈上任何
  策略都未超过 0.56 cm）。
* 部署包旧参考 `dance1_subject3_255_706` 在 MuJoCo 里没有真实腾空相（0 帧）；选定舞蹈 `dance2_subject4_6300_6450`
  的腾空只有 9/7 段、最长 3/4 帧（60–80 ms），踝误差 −3 %/力矩 −22 % 只是碎帧统计；腾空 wy_std 反而 +17 %。
  gap #1 需换有连续腾空（≥25 帧）的片段或真机复测。库内多腾空片段（1305/2655/2610）已复测：真实无接触
  腾空仅 2–28 帧，dr_v3/旧/x0.5 结果混合，gap #1 未一致缩小（见报告 §12.6）。
* 真机复测需要采集：选定舞蹈的踝跟踪误差/踝力矩（单脚支撑、腾空、双撑分相）、双撑 wy_std 与 4 Hz 频谱、
  f=150..225 的俯仰角与 CoM_x；并确认部署播放的片段与三项指标的口径。
