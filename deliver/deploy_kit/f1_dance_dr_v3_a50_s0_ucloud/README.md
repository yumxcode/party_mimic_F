# f1_dance_dr_v3_a50_s0_ucloud — torso-payload DR candidate (deploy reference)

**这不是主交付包。** 主交付仍是 `f1_dance_dr_v1_a50_s0_ucloud`（选定舞蹈
`dance2_subject4_6300_6450`，在全身 CoM 0.56 cm 下完成 249/249）。本包是 **dr_v3（躯干 payload
质量×位置 DR，全身 CoM ≈ ±3.3 cm）** 的候选，针对用户口述的部署参考 `dance1_subject3_255_706`：
它在 dance1 上的单撑跟踪更好、可覆盖全身 CoM 到 2.6 cm，但在选定舞蹈上 0.56–3.2 cm 全部跌倒，
因此不能替换主交付。

## 接口（与主交付一致）

| 输入 | 形状 | 说明 |
|---|---|---|
| `proprio` | `[1, 930]` | 本体观测历史（10 帧 × 93） |
| `root_quat_hist` | `[1, 80]` | 根四元数历史（10 帧 × 8） |
| `ref_joint_pos` | `[1, 348]` | 未来 10 帧 × 29 关节 + 当前 |
| `ref_root` | `[1, 84]` | 未来 10 帧 × 8 根状态 + 当前 |
| 输出 `action` | `[1, 29]` | float32；目标 = q0 + action_scale·action；50 Hz，H=10，K=10 |

踝 action_scale：pitch 0.5039、roll 0.6067（踝 x0.5）；其余关节与主交付相同。yaml 含 kp/kd/q0/action_scale。

## 结果（ucloud，12k it / 4096 envs / seed 0）

| 指标 | dr_v1 x0.5（主交付） | **dr_v3（本包）** | 旧策略 |
|---|---|---|---|
| nominal 选定舞蹈：joint_err | **0.0445** | 0.0469（+5.4 %） | 0.0540 |
| nominal 选定舞蹈：单撑踝误差 / 力矩 | **0.0582 / 8.06** | 0.0606 / 7.72 | 0.0633 / 9.98 |
| nominal dance1：单撑踝误差 / 力矩 | 0.0393 / 7.11 | **0.0357 / 6.76**（−9.6 % / −4.4 %） | 0.0395 / 7.07 |
| nominal dance1：双撑 wy_std | 0.288 | 0.288 | 0.298 |
| 全身 CoM 0.56/1.5/2.6/3.2 cm（dance1） | 0.56/1.5 跌倒，2.6/3.2 完成（非单调） | **0.56/1.5/2.6 完成 750，3.2 跌倒 635** | 0.56 完成，1.5/2.6/3.2 跌倒 |
| 全身 CoM 0.56/1.5/2.6/3.2 cm（选定舞蹈） | 0.56 完成 249，1.5/2.6/3.2 跌倒 | 0.56/1.5/2.6/3.2 全部跌倒（98/84/86/138） | 0.56 跌倒 |

## 使用建议

- 若部署的是 `dance1_subject3_255_706` 且关注用户口述的 CoM 后仰：可试本包，它在 dance1 上单撑
  跟踪更好、覆盖到 2.6 cm；**3.2 cm 仍会跌倒**，需要真机确认 CoM_x 定义后再决定是否继续加宽。
- 若部署的是选定舞蹈 `dance2_subject4_6300_6450`：**不要用本包**，用主交付 `f1_dance_dr_v1_a50_s0_ucloud`。
- 训练配置：`src/partymimic/f1/f1_constants.py` 的 `dr_v3`（`torso_payload=6.0`,
  `torso_payload_pos=(-0.21, 0.21)`, `torso_payload_p0=0.25`）；脚本
  `scripts/f1_ucloud_sim2real_train_v3.sh`；checkpoint md5 `186c8ea9c2a7b047bc5c62452322c547`
  （`eval/f1_dance_dr_v3_a50_s0_ucloud/`）；评估 JSON `eval/f1_sim2real/v3_*.json`。
