# f1_dance_drlite_k1_t1ft_a50_s0_ucloud — sim2real fix #2 试验包：D + 根 xy 位置核 + 短程倾斜微调

**是什么**（2026-12-11，ucloud 训练，seed 0，上游 PartyMimic `8ee9894`）：
1. 以回退包 D 的配置（`dr_v1_lite` + 踝 ×0.5）加一个训练奖励项——根 xy 位置核 `0.25 · exp(−|p_xy − p_ref_xy|² / 0.05²)`
   （档 `k1`，不进部署）——训 12k it / 4096 envs（臂 F3）；
2. 再以 F3 的权重为起点（`--init`），把 IMU 倾斜域随机化（±1°）真正接进策略观测（`PM_F1_TILT_IN_OBS=1`）微调 3000 it。

**它过不了什么**：全部预注册验收门 A1–A5 通过，单撑踝跟踪守卫通过（0.0576 rad，旧包 0.0569）；不过的是本轮自定的
joint_err 守卫（旧包 +0.005 rad）——0.0497 rad，超 0.0005 rad（+12%），并且在 15 s 的 dance1 上末端位移比旧包大（5.2 vs 3.6 cm）。

**哪些是可复现的（三种子，2026-12-12）**：把 IMU 倾斜 DR 接进策略观测后，俯仰零偏下的前倾变小——自 F3 s0 的三次微调（seed 0 / 1 / 2）
前倾增益 −0.78 / −0.77 / −0.78 °/°，而不带倾斜 DR 的旧包配置、D、F3 共 9 次训练都在 −1.01…−1.12；按事先写定的判据
（中位数之差大于两个配置极差的较大者），这是本包相对旧包配置 **12 项指标里唯一**超出种子范围的差别。
其余都没有可分辨的差别：下表的位移 −42 %、滑移 −10 %、零偏漂移斜率 0.50 只是 seed 0 单次微调的数字（三次微调的末端位移极差 70 cm：
5.3 / 76.2 / 7.0 cm），joint_err 0.0536 (0.011) 对 0.0487 (0.006)、滑移 2.01 (0.28) 对 2.17 (0.12)。
过门也不可复现：三次微调过门 2/3（held-out 平贴率 97.6/100、98.4/81.5、97.6/91.2）。
所以本包只适合当“验证倾斜 DR 这条路”的真机试验包（与旧包 A/B，先量 IMU 零偏），不是“已修好”的包。
完整数据见 `docs/sim2sim_report_fix2.md` §9.9.2。

部署接口与现用部署完全一致；`*_deploy.yaml` 与旧包逐字节相同（仅 `model_path` 不同）。

## 文件

| 文件 | 内容 |
|---|---|
| `f1_dance_drlite_k1_t1ft_a50_s0_ucloud_deploy.onnx`（36.5 MB，md5 `ddefa756fc5a322cbeb2f8dd88037242`） | 部署图：`proprio [930]`、`root_quat_hist [80]`、`ref_joint_pos [348]`、`ref_root [84]` → `action [29]`（float32，无 batch 维，H=10，K=10，50 Hz） |
| `f1_dance_drlite_k1_t1ft_a50_s0_ucloud_deploy.yaml` | 关节顺序、`default_joint_pos`、`action_scale`（踝 0.5039 / 0.6067）、kp / kd、tracked bodies |
| `f1_dance_drlite_k1_t1ft_a50_s0_ucloud_deploy.check.npz` | 一组输入 + torch 输出，真机侧冒烟测试用 |
| `reference/dance2_subject4_6300_6450.npz` | 选定舞蹈参考（249 帧 / 4.98 s） |
| `manifest.json` / `manifest.csv` / `MD5SUMS.txt` | 片段与回放指标、文件校验和 |

## 相对旧包的变化（选定舞蹈，CPU MuJoCo 部署图回放，`tools/f1_sim2real_metrics.py` v2.1；**seed 0 单次训练**）

| 指标 | 旧包 | 回退包 D | 本包 |
|---|---|---|---|
| 预注册验收门 A1–A5（held-out A4） | PASS（96.4 / 100） | PASS（97.2 / 92.8） | PASS（97.6 / 100） |
| joint_err rad / 局部刚体误差 mm | 0.0442 / 14.4 | 0.0483 / 15.6 | 0.0497 / 16.9 |
| 单撑踝误差 rad | 0.0569 | 0.0612 | 0.0576 |
| 末端相对参考位移 cm / 前向速度偏差 cm/s | 9.06 / +0.92 | 7.69 / +0.03 | 5.28 / −0.82 |
| 俯仰零偏下的前倾增益、漂移斜率 | −1.01 °/°、1.14 cm/s/° | −1.05 °/°、1.61 | −0.78 °/°、0.50 |
| 支撑相滑移 cm/支撑（标称 / μ=0.4） | 2.17 / 3.25 | 2.05 / 2.93 | 1.95 / 3.01 |
| 压力中心在前脚掌（前四分之一）的时间 | 64.1% | 62.3% | 55.9% |
| dance1（15 s）末端位移 / 单撑踝 | 3.6 cm / 0.0375 | 0.8 / 0.0390 | 5.2 / 0.0420 |
| 全身 CoM 后移 3.2 cm 时的末端位移 cm | 16.5 | 10.4 | 18.3 |

## Checkpoint

`deliver/sim2real_fix2_train/f1_dance_drlite_k1_t1ft_a50_s0_ucloud/last.pt`（135,278,401 B，md5
`99ba531fe6823e83f4f93795e4171efb`，微调 3000 it / 4096 envs / seed 0）与同目录的 `train_log.csv` / `args.json`。
它的起点 F3 的 checkpoint（12k it）在 ucloud `/root/ucloud-tmp/fix2/train/f1_dance_drlite_k1_a50_s0_ucloud/last.pt`，训练日志在
`deliver/sim2real_fix2_train/f1_dance_drlite_k1_a50_s0_ucloud/`。复现：

```bash
bash scripts/f1_ucloud_sim2real_train_fix2.sh arm dr_v1_lite k1 0            # F3
bash scripts/f1_ucloud_fix2_finetune.sh f1_dance_drlite_k1_t1ft_a50_s0_ucloud \
     /root/ucloud-tmp/fix2/train/f1_dance_drlite_k1_a50_s0_ucloud/last.pt 3000 dr_v1_lite_t1
```

## 接口（与现用部署一致）

* 输入：`proprio`（H×93）、`root_quat_hist`（H×8）、`ref_joint_pos`（(K+2)×29）、`ref_root`（(K+2)×7）。
* 输出：`action [29]`；关节目标 = `q0 + action_scale · action`；PD 增益取 yaml；20 ms 保持。
