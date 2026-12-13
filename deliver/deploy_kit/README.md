# 部署包（deploy_kit）：策略 ONNX + 参考轨迹（舞蹈策略 1 段，两个合一策略走 / 跑 / 舞各 1 段）

每个目录自包含（35–38 MB），可整体拷到机器人侧：

```
<policy>/
  <policy>_deploy.onnx        部署图：参考动作作为输入（接口见 ../sim2real_policies/ONNX_DEPLOY_INTERFACE.md）
  <policy>_deploy.yaml        kp / kd / q0 / action_scale / 关节顺序（与 src/partymimic/f1/f1_constants.py 一致）
  <policy>_deploy.check.npz   一组输入 + torch 期望输出，真机侧冒烟测试用
  reference/<clip>.npz        参考轨迹（50 Hz PartyMimic npz：joint_pos (T,29)、body_pos_w (T,1,3)、body_quat_w (T,1,4) wxyz）
  manifest.csv / manifest.json  每段：来源、时长、部署图回放结果、验收门结果
```

| 策略目录 | 参考轨迹 | 时长 | 部署图回放 | 验收门 |
|---|---|---|---|---|
| `f1_dance_v6b_s0/` | `dance1_subject3_255_706`（舞蹈） | 15.0 s | 不倒，body 8.7 mm | A1–A5 全过 |
| `f1_all_s0/` | `B3_walk1`（直线走 0.8 m/s） | 7.6 s | 不倒，body 9.9 mm | W1–W9 全过 |
| | `LAFAN_run_moderate_s2`（中速直线跑，v7 参考） | 3.0 s | 不倒，body 14.2 mm | R4、R9 不过 |
| | `dance1_subject3_255_706`（舞蹈） | 15.0 s | 不倒，body 9.9 mm | A1–A5 全过 |
| `f1_all_e6b_s0/` | `B3_walk1` | 7.6 s | 不倒，body 9.9 mm | W1–W9 全过 |
| | `LAFAN_run_moderate_s2`（**e1g 参考**，取自它自己的训练库 `data/motions/f1_run_e1g`） | 3.0 s | 不倒，body 13.7 mm | R4、R9 不过* |
| | `dance1_subject3_255_706` | 15.0 s | 不倒，body 9.4 mm | A1–A5 全过 |

\* e6b 的跑段门结果取自用 v7 参考做的验收记录；e1g 参考的回放（不倒、13.7 mm）是本包单独跑的。

**舞蹈线 sim2real（2026-12-10 / 12-11 / 12-12）**：`f1_dance_dr_v1_a50_s0_ucloud/`（第一次修复：dr_v1 + 踝 ×0.5，现用基线）、
`f1_dance_drlite_a50_s0_ucloud/`（fix #2 回退包：收小偏心 DR，seed 0 上 A1–A5 全过；**三种子下与基线无可分辨差别，不是对前漂的修复**）与
`f1_dance_drlite_k1_t1ft_a50_s0_ucloud/`（fix #2 试验包：回退包的配置 + 根 xy 位置核 + 倾斜 ±1° DR 进观测的短程微调，seed 0 上 A1–A5 全过；
**前倾增益 −1.03 → −0.78 °/° 是三种子下唯一复现的改善**，其余指标与基线无可分辨差别）。三个包的接口与 yaml 相同（仅 `model_path` 不同），各目录内有 README；
新旧对比、三种子结果与未解决项见 `docs/sim2sim_report_fix2.md`（§9.9.2）；上真机的 A/B 建议（现用包 vs 回退包 vs 试验包）见该报告 §10 末尾。

选段原则：走、舞各取该策略在预注册验收里**全门通过**的片段；跑没有全门通过的片段，取失败门最少、滑移最小的 `LAFAN_run_moderate_s2`（R4 承载相平贴 ~70 %、R9 无腾空相——三个策略共有的缺口）。换别的片段时直接替换 `reference/` 里的 npz（同格式），该策略能播的全部片段及逐段回放结果在 `data/motions/{f1,f1_all,f1_all_e6b,f1_run_e1g}/` 与 `eval/<policy>/deploy_onnx/`。

## 注意

1. 跑步段都没有腾空相，上机只当"快速迈步"看，不要当跑步验证；e6b 的 run 参考是 e1g 版本，与 f1_all_s0 的 v7 版本内容不同，不要互喂。
2. 片段最后 11 帧（0.22 s）部署图把参考速度当成"停止"（接口文档 §4）；`B3_walk1`（381 帧）与跑段都在运动中截止，想稳一点可播到 T−11 帧切换保持，或在 npz 末尾追加 ≥12 帧末帧副本。
3. 走的参考是 v7 平脚掌配方；12-01 之后的 roll / v6 参考属于 E7–E11 模型，不能喂这三个策略。
4. 真机播放：`tools/f1_deploy_inputs.DeployInputs("reference/<clip>.npz", q0)`，上电对齐运动系后 `reset()` → 每拍 `inputs()` → onnxruntime → `act()` → `observe()`。
5. 回放 = 部署 ONNX 在训练物理（CPU MuJoCo、无噪声）下从第 0 帧整段播放；不倒是上机的必要条件，不是充分条件。

生成：`work/build_deploy_kit.py` → `tools/f1_deploy_check.py` 回放 → `work/deploy_kit_manifest.py`（2026-12-02）。
