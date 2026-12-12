# f1_dance_drlite_a50_s0_ucloud — sim2real fix #2 回退包：收小偏心 DR + 踝 action_scale ×0.5

**交付策略**（2026-12-11，ucloud 训练；12k it / 4096 envs / seed 0，上游 PartyMimic `8ee9894`）。相对上一次的交付
`f1_dance_dr_v1_a50_s0_ucloud` 只改一处：DR 档 `dr_v1` → `dr_v1_lite`——

- com_body 与各连杆质量 ×0.95–1.05（原 ×0.9–1.1）；
- com_body 局部 CoM：x ∈ [−2.5, +1.0] cm（原 ±4 cm；+x = 前）、y / z ±3 cm（原 ±5 cm）。全身口径的 CoM 散布 x 标准差 0.44 → 0.19 cm；
- 其余 dr_v1 项（接触、PD、armature、阻尼、力矩限幅、关节零偏、观测噪声、IMU 倾斜 / 零偏、动作延迟）、踝 action_scale ×0.5、奖励都不变。

部署接口与现用部署完全一致；`*_deploy.yaml` 与旧包逐字节相同（仅 `model_path` 不同），可直接替换。

## 文件

| 文件 | 内容 |
|---|---|
| `f1_dance_drlite_a50_s0_ucloud_deploy.onnx`（36.5 MB，md5 `2273b5b31c2972e4747848af989d312c`） | 部署图：`proprio [930]`、`root_quat_hist [80]`、`ref_joint_pos [348]`、`ref_root [84]` → `action [29]`（float32，无 batch 维，H=10，K=10，50 Hz） |
| `f1_dance_drlite_a50_s0_ucloud_deploy.yaml` | 关节顺序、`default_joint_pos`、`action_scale`（踝 0.5039 / 0.6067）、kp / kd、tracked bodies；与 `src/partymimic/f1/f1_constants.py` 逐项一致 |
| `f1_dance_drlite_a50_s0_ucloud_deploy.check.npz` | 一组输入 + torch 输出，真机侧冒烟测试用 |
| `reference/dance2_subject4_6300_6450.npz` | 选定舞蹈参考（50 Hz PartyMimic npz，249 帧 / 4.98 s） |
| `manifest.json` / `manifest.csv` / `MD5SUMS.txt` | 片段与回放指标、文件校验和 |

## 相对旧包的变化（选定舞蹈，CPU MuJoCo 部署图回放，`tools/f1_sim2real_metrics.py` v2.1；**seed 0 单次训练**）

| 指标 | 旧包 | 本包 |
|---|---|---|
| 预注册验收门 A1–A5 | PASS | PASS |
| joint_err rad / 单撑踝误差 rad | 0.0442 / 0.0569 | 0.0483（+9%）/ 0.0612（+7.5%） |
| 末端相对参考位移 cm / 前向速度偏差 cm/s | 9.06 / +0.92 | 7.69（−15%） / +0.03 |
| 支撑相滑移 cm/支撑（标称 / μ=0.4） | 2.17 / 3.25 | 2.05 / 2.93 |
| 俯仰零偏下的前倾增益、漂移斜率 | −1.01 °/°、1.14 cm/s/° | −1.05 °/°、1.61 cm/s/°（未改善） |

**三种子后的结论（务必读，2026-12-12）**：同配置共训了 3 个种子（seed 0 / 1 / 2），**本包相对旧包没有可分辨的差别，不是对前漂的修复**：

| 3 个训练种子，中位数（极差） | 旧包配置（含 A22 交付包） | 本包的配置（dr_v1_lite） |
|---|---|---|
| A1–A5 通过次数；held-out 平贴率（各种子） | 2/3；96.4/100、96.8/97.6、96.4/77.1 | **1/3**；97.2/92.8、94.8/57.8、69.1/76.3 |
| joint_err rad / 单撑踝误差 rad | 0.0487 (0.006) / 0.0670 (0.011) | 0.0464 (0.003) / 0.0612 (0.006) |
| 末端相对参考位移 cm / 前向速度偏差 cm/s | 9.06 (9.3) / +0.07 (1.2) | 7.69 (8.3) / +0.03 (3.2) |
| 支撑相滑移 cm/支撑（标称 / μ=0.4） | 2.17 (0.12) / 3.25 (0.20) | 2.18 (0.30) / 3.13 (0.70) |
| 俯仰零偏下的前倾增益、漂移斜率 | −1.03 °/°、1.14 cm/s/° | −1.05 °/°、1.61 cm/s/°（未改善） |

按事先写定的判据（中位数之差大于两个配置极差的较大者才算有差别），12 项指标里 **0 项**有差别；上表的 seed 0 数字
（位移 −15 %、速度偏差归零、滑移 −5 %）只是单次训练的结果。本包的过门也不可复现（3 次里 1 次）。它只作回退：
接口、yaml 与现用包一致，可直接替换，但不要期待它改善前漂或打滑。对准“零偏 → 重心冲前脚掌”的是试验包
`f1_dance_drlite_k1_t1ft_a50_s0_ucloud`（前倾增益 −0.78 °/°，三次微调一致）。完整对比、取舍与需要真机确认的口径见
`docs/sim2sim_report_fix2.md`（§4、§8、§9.9.2、§10）。

## Checkpoint

`deliver/sim2real_fix2_train/f1_dance_drlite_a50_s0_ucloud/last.pt`（135,278,337 B，md5
`d2affbec9c78aaf461f7f5f69e9101cf`，12k it / 4096 envs / seed 0）与同目录的 `train_log.csv` / `args.json`。
`.pt` 被 `.gitignore` 忽略，未入 git；ucloud 另一份在 `/root/ucloud-tmp/fix2/train/f1_dance_drlite_a50_s0_ucloud/`。
训练：`bash scripts/f1_ucloud_sim2real_train_fix2.sh d`。

## 接口（与现用部署一致）

* 输入：`proprio`（H×93：q−q0、qd、根角速度、重力方向、上一拍动作）、`root_quat_hist`（H×8：机器人根四元数 +
  参考根四元数）、`ref_joint_pos`（(K+2)×29，帧 f…f+K+1）、`ref_root`（(K+2)×7）。
* 输出：`action [29]`；关节目标 = `q0 + action_scale · action`；PD 增益取 yaml；20 ms 保持。
* 逐拍流程见 `deliver/sim2real_policies/ONNX_DEPLOY_INTERFACE.md` §2 与 `tools/f1_deploy_inputs.py`。
